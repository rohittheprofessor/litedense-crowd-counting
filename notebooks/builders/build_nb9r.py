import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py", "experiments.py", "evaluate.py", "speed.py", "figures.py", "qnrf.py", "revision.py",
         "posthoc.py", "revision_analysis.py", "speed_video.py"]
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md("""
# Stage 9R — final test evaluation of the revision experiments

**Run this only after the Kaggle runner reports that every revision run is finished** (its progress table shows all rows complete). It uses the test set once for the revision runs; the main-study test predictions from Stage 9 are reused, not recomputed.

**Before you start**
1. Download the **last** `rev_state_XX.zip` from the runner's Output tab and upload it to **Drive → crowd_density_project → kaggle_outputs**.
2. Download the QNRF preparation notebook's output (the `qnrf_prepared` folder, as a zip) and upload it to the same `kaggle_outputs` folder.
3. **Runtime → T4 GPU**, then **Run all**. About 1–1.5 hours: UCF-QNRF test images are large.
""")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib, shutil
code_dir = pathlib.Path("{CODE_DIR}"); code_dir.mkdir(parents=True, exist_ok=True)
shutil.rmtree(code_dir / "__pycache__", ignore_errors=True)
''')
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())
md("## 1 — Restore the revision runs and the UCF-QNRF data")
code(r'''
import os, sys, json, zipfile, importlib, pathlib
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
from crowdlib.common import PROJECT, EXTRACT_ROOT, ensure_extracted
KO = PROJECT / "kaggle_outputs"
os.environ["CROWD_PROJECT"] = str(PROJECT)
# UCF-QNRF images next to the extracted ShanghaiTech images (same root, as in the Kaggle runner)
ensure_extracted()
qz = sorted(KO.glob("*qnrf*.zip"))
assert qz, "Upload the QNRF preparation output (zip) to crowd_density_project/kaggle_outputs first."
if not (EXTRACT_ROOT / "qnrf2048").exists():
    with zipfile.ZipFile(qz[0]) as z:
        z.extractall("/content/qnrf_tmp")
    qdir = next(p.parent for p in pathlib.Path("/content/qnrf_tmp").rglob("dataset_manifest_qnrf.csv"))
    shutil.move(str(qdir / "qnrf2048"), str(EXTRACT_ROOT / "qnrf2048"))
    for f, sub in (("dataset_manifest_qnrf.csv", "results"), ("val_split_qnrf_seed2026.json", "splits")):
        shutil.copy(qdir / f, PROJECT / sub / f)
for n in ["common", "density", "prep", "data", "models", "losses", "train", "analysis", "evaluate", "revision", "posthoc", "revision_analysis", "figures"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib import revision as R, revision_analysis as RA, figures as F
R.restore(sorted(KO.glob("rev_state_*.zip")), PROJECT)
import torch, pandas as pd, numpy as np, matplotlib.pyplot as plt
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", DEVICE)
''')
md("""
## 2 — Completeness, validation-only collapse flags (frozen), one test evaluation, all revision analyses

If any revision run is missing, this cell stops **before** the test set is used.
""")
code(r'''
allr, out = RA.run(PROJECT, DEVICE)
pd.set_option("display.float_format", lambda v: f"{v:.3f}")
for k in ("l2_collapse_study", "summary", "comparisons", "density_bins", "complexity_new"):
    print(f"\n=== {k.upper()} ===")
    df = out[k]
    if k == "comparisons":
        df = df[["family", "part", "A", "B", "n_seeds_A", "n_seeds_B", "MAE_A", "MAE_B", "ratio", "two_level_ratio_lo", "two_level_ratio_hi",
                 "img_ratio_lo", "img_ratio_hi", "seed_ratio_lo", "seed_ratio_hi", "diff", "two_level_diff_lo", "two_level_diff_hi",
                 "seed_p", "seed_p_holm", "two_level_p", "informative"]]
    print(df.to_string(index=False))
''')
md("## 3 — Figures")
code(r'''
FIG = PROJECT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
order = ["A1-FIX", "A2-FIX", "A3", "A4", "MC-DM", "C4-DM", "C-L2-FIX", "C-DM", "C-DM-400"]
rev_view = allr[allr.config.isin(order)]
figs = {"figR_seed_strip_SH": F.seed_strip(rev_view, parts=("A", "B"), order=order),
        "figR_seed_strip_QNRF": F.seed_strip(rev_view, parts=("Q",), order=order, title_suffix=" (UCF-QNRF)")}
summ = out["summary"]; agg = summ.rename(columns={"MAE_mean": "MAE_mean", "MAE_sd": "MAE_sd"})
cx = pd.read_csv(PROJECT / "results" / "stage9_complexity.csv")
gm = dict(zip(cx.config, cx["GMACs_1280x720"])); gm.update(dict(zip(out["complexity_new"].config, out["complexity_new"]["GMACs_1280x720"])))
gm["C-DM-400"] = gm["C-DM"]; gm["C-L2-FIX"] = gm["C-L2"]
labels = {"A4": "LiteDense A4", "C-DM": "CSRNet DM (200 ep)", "C-DM-400": "CSRNet DM (400 ep)", "MC-DM": "MobileCount", "C4-DM": "1/4-CSRNet"}
figs["figR_accuracy_vs_compute"] = F.accuracy_vs_compute(agg, gm, parts=("A", "B", "Q"), configs=labels)
for n, f in figs.items():
    f.savefig(FIG / f"{n}.png", dpi=200, bbox_inches="tight"); f.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); plt.show()
''')
md("## 4 — Package the results")
code(r'''
outz = PROJECT / "results" / "stage9R_results.zip"
with zipfile.ZipFile(outz, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((PROJECT / "results").rglob("*")):
        if f.is_file() and f != outz and f.suffix in (".csv", ".json", ".png", ".pdf") and "val_predictions" not in f.parts:
            z.write(f, f.relative_to(PROJECT / "results").as_posix())
    for f in sorted((PROJECT / "plans").glob("revision_*.json")):
        z.write(f, f"plans/{f.name}")
print(outz, f"{outz.stat().st_size / 1e6:.1f} MB"); print("STAGE 9R COMPLETE")
''')
nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage9R_Revision_Test_Evaluation.ipynb"))
print("written", len(cells))
