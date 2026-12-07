import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py", "experiments.py", "evaluate.py", "speed.py", "figures.py"]
MODS = [f[:-3] for f in FILES if f != "__init__.py"]
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 9 — final test evaluation, statistics and real-time benchmarks

**Run this only after all 6 Kaggle chunks have finished.** It uses the test set, so it is the last step before writing the paper.

**Before you start**
1. On Google Drive, create the folder `crowd_density_project/kaggle_outputs/` and upload `runs_chunk1.zip` … `runs_chunk6.zip` into it.
2. In Colab: **Runtime → Change runtime type → T4 GPU**. The speed results must come from the same GPU model that the paper reports.
3. **Runtime → Run all.** This takes about 40–70 minutes. Keep the tab open. If Colab disconnects, run it again: finished predictions are cached on Drive, so it carries on where it stopped.

**What it does, in order**
1. Merges the Kaggle runs into Drive and checks that all 80 runs are finished and have the planned configuration. **If any are missing, it stops before touching the test set.**
2. Flags collapsed runs using **validation data only**, and freezes those flags and the analysis plan in a file **before** the test set is opened.
3. Evaluates every run's best checkpoint (chosen on validation) once on the test set.
4. Summary tables across seeds, with and without collapsed runs; Welch t-tests with Holm correction; the H1 ratio.
5. Parameters and GMACs.
6. Speed: GPU model-only, end-to-end (JPEG decode included), and CPU, with the measurement protocol recorded.
7. Figures, and a `stage9_results.zip` to download and send to me.
""")
code(f'''
from google.colab import drive
drive.mount("/content/drive")
import pathlib, shutil
code_dir = pathlib.Path("{CODE_DIR}")
code_dir.mkdir(parents=True, exist_ok=True)
shutil.rmtree(code_dir / "__pycache__", ignore_errors=True)   # never import stale compiled code
''')
md("## 0 — Write the `crowdlib` package (same code as the training stages, plus Stage 9 modules)")
for name in FILES:
    code(f"%%writefile {CODE_DIR}/{name}\n" + (SRC / name).read_text())
code(r'''
import sys, importlib, json, os, time
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
for n in MODS:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib import evaluate as V, figures as F, speed as S, experiments as E, prep
from crowdlib.common import PROJECT, EXTRACT_ROOT, ensure_extracted, load_manifest, load_split
from crowdlib.analysis import load_best
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
assert (pathlib.Path(V.__file__).stat().st_size > 9000), "old evaluate.py imported: re-run the cells above"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

ZIP_DIR = PROJECT / "kaggle_outputs"
RES = PROJECT / "results"; FIG = RES / "figures"; FIG.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_SPEED = True             # set False only for a dry run without a GPU
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
'''.replace("MODS", repr(MODS)))

md("""
## 1 — Merge the Kaggle runs and check completeness

Expected: `Complete: 80/80`. If the number is lower, the cell stops and lists the missing runs. Send me that list. Do not continue: the test set must not be opened until every planned run exists.
""")
code(r'''
ensure_extracted()
manifest, split_def = load_manifest(), load_split()
zips = sorted(ZIP_DIR.glob("runs_chunk*.zip"))
print("zips found:", [z.name for z in zips])
g = V.gather_zips(ZIP_DIR, PROJECT)
print(f"added {len(g['added'])} runs, {len(g['already_present'])} already on Drive")
if g["paused_in_zips"]:
    print("runs paused inside the zips (not finished on Kaggle):", g["paused_in_zips"])
plan = json.loads((PROJECT / "plans" / "main_plan.json").read_text())
comp = V.completeness(plan, PROJECT)
print(f"Complete: {int(comp.complete.sum())}/{len(comp)}")
if not comp.complete.all():
    print(comp[~comp.complete].to_string(index=False))
    raise SystemExit("STOP: some planned runs are missing or have a different configuration. The test set was NOT used.")
E.trim_finished(plan)
''')

md("""
## 2 — Collapse flags from validation only, then freeze them

A run is flagged **collapsed** if, on the validation images, its best checkpoint predicts on average less than 10% of the true count. This rule was fixed before any test evaluation. The flags are written to `results/stage9_frozen_decisions.json` together with the list of comparisons. If this cell is run again and the flags come out different, it refuses to continue.
""")
code(r'''
flags = V.validation_collapse(plan, manifest, split_def, DEVICE, PROJECT)
frozen = V.freeze_collapse(flags, PROJECT)
print("frozen at (UTC):", frozen["frozen_at_utc"], "| sha256", frozen["sha256"][:16],
      "| test prediction files existing at freeze time:", frozen["test_predictions_existing"])
print(f"collapsed runs: {int(flags.collapsed.sum())}/{len(flags)}")
print(flags[flags.collapsed].to_string(index=False) if flags.collapsed.any() else "(none)")
flags.to_csv(RES / "stage9_val_collapse.csv", index=False)
''')

md("""
## 3 — Test-set evaluation (once)

Each run's `best.pt` is the checkpoint chosen on validation. It is evaluated on the official test images of its part (A: 182, B: 316), counted from the original annotations. Per-image predictions are saved to `results/test_predictions/`. On a re-run they are read back, not recomputed.
""")
code(r'''
t0 = time.time()
res = V.test_evaluation(plan, manifest, split_def, DEVICE, PROJECT)
res = res.merge(flags[["run", "collapsed", "val_MAE", "val_pred_to_gt_ratio"]], on="run")
n_img = res.groupby("part").n_images.first().to_dict()
assert n_img.get("A") == 182 and n_img.get("B") == 316, f"unexpected test-set sizes {n_img}"
res.to_csv(RES / "stage9_test_per_run.csv", index=False)
print(f"evaluated {len(res)} runs in {(time.time() - t0) / 60:.1f} min; test images per part {n_img}")
''')

md("## 4 — Results across seeds and pre-declared comparisons")
code(r'''
agg_all, agg_ex = V.aggregate(res, False), V.aggregate(res, True)
cmp_all, cmp_ex = V.compare(res, False), V.compare(res, True)
h1 = [r for r in (V.h1_ratio(res, "A"), V.h1_ratio(res, "B")) if r]
for nm, df in [("agg_all", agg_all), ("agg_excl_collapsed", agg_ex), ("cmp_all", cmp_all),
               ("cmp_excl_collapsed", cmp_ex), ("h1_ratio", pd.DataFrame(h1))]:
    df.to_csv(RES / f"stage9_{nm}.csv", index=False)
cols = ["part", "config", "n_seeds", "n_collapsed_all", "MAE_mean", "MAE_sd", "MAE_CI95_lo", "MAE_CI95_hi", "RMSE_mean", "RMSE_sd"]
print("=== TEST RESULTS, collapsed runs EXCLUDED (mean over seeds) ===")
print(agg_ex[cols].round(2).to_string(index=False))
print("\n=== TEST RESULTS, ALL runs ===")
print(agg_all[cols].round(2).to_string(index=False))
print("\n=== COMPARISONS (diff = MAE(A) - MAE(B); negative favours A), collapsed excluded ===")
print(cmp_ex.round(4).to_string(index=False))
print("\n=== COMPARISONS, all runs ===")
print(cmp_all.round(4).to_string(index=False))
print("\n=== H1 ratio MAE(A4)/MAE(C-DM), target <= 1.15 ===")
print(pd.DataFrame(h1).round(3).to_string(index=False))
''')

md("## 5 — Parameters and compute")
code(r'''
cx = V.complexity_table(plan)
cx.to_csv(RES / "stage9_complexity.csv", index=False)
print(cx.to_string(index=False))
''')

md("""
## 6 — Real-time benchmarks (T4)

Protocol, also saved in `stage9_speed_protocol.json`:
* **Model-only:** the input is already on the GPU, timed with CUDA events. 50 warm-up and 300 timed iterations; median and IQR are reported. Batch 1 and 8; FP32 and FP16 (autocast).
* **End-to-end, batch 1:** JPEG bytes in memory → decode → resize → normalise → copy to GPU → forward → count → back to Python. Images are **validation** images re-encoded as JPEG at quality 90. 20 warm-up and 200 timed frames. Nothing is pipelined, so this is a conservative figure.
* **CPU:** FP32, batch 1, at 1280×720.

Do not use the Colab tab for anything else while this runs.
""")
code(r'''
if RUN_SPEED:
    assert DEVICE.type == "cuda", "GPU required: Runtime > Change runtime type > T4 GPU"
    env = S.environment(); print(env)
    (RES / "stage9_environment.json").write_text(json.dumps(env, indent=1))
    proto = {"model_only": {"warm": 50, "iters": 300, "timer": "CUDA events", "stat": "median, IQR"},
             "end_to_end": {"warm": 20, "iters": 200, "batch": 1, "source": "validation images, JPEG q90 in memory",
                            "includes": ["JPEG decode", "resize", "normalise", "H2D copy", "forward", "count to host"]},
             "cpu": {"precision": "FP32", "batch": 1}, "cudnn_benchmark": True, "autocast_fp16": True}
    (RES / "stage9_speed_protocol.json").write_text(json.dumps(proto, indent=1))
    RESOS = {"640x360": (360, 640), "1280x720": (720, 1280), "1920x1080": (1080, 1920)}
    ARCH = {"LiteDense A1 (no ctx)": "A1", "LiteDense A4": "A4", "LiteDense A5 (+ECA)": "A5", "CSRNet": "C-DM"}
    first = {it["config_id"]: it["cfg"]["name"] for it in plan[::-1] if it["cfg"]["part"] == "A"}
    models = {lab: load_best(first[cid], PROJECT, "cpu")[0] for lab, cid in ARCH.items()}
    rows = []
    for lab, m in models.items():
        for rn, (h, w) in RESOS.items():
            for batch in (1, 8):
                for prec in ("FP32", "FP16"):
                    try:
                        r = S.gpu_latency(m, h, w, batch, amp=(prec == "FP16"))
                    except torch.cuda.OutOfMemoryError:
                        r = {"median_ms": np.nan, "fps": np.nan, "note": "out of memory"}
                    torch.cuda.empty_cache()
                    rows.append({"model": lab, "resolution": rn, "batch": batch, "precision": prec, **r})
        print("model-only done:", lab)
    gpu_df = pd.DataFrame(rows); gpu_df.to_csv(RES / "stage9_speed_model_only.csv", index=False)

    val = manifest[manifest.image.isin(split_def["A"]["val"]) & (manifest.part == "A")]
    jpegs = S.encode_jpegs([prep.load_image_rgb(p) for p in val.img_path])
    rows = []
    for lab in ("LiteDense A4", "CSRNet"):
        for rn, (h, w) in RESOS.items():
            for prec in ("FP32", "FP16"):
                r = S.end_to_end(models[lab], jpegs, h, w, amp=(prec == "FP16"))
                rows.append({"model": lab, "resolution": rn, "precision": prec, **r})
    e2e = pd.DataFrame(rows); e2e.to_csv(RES / "stage9_speed_end_to_end.csv", index=False)

    rows = []
    for lab in ("LiteDense A4", "CSRNet"):
        for th in sorted({1, os.cpu_count()}):
            it_ = (3, 15) if lab.startswith("Lite") else (1, 5)
            rows.append({"model": lab, "resolution": "1280x720",
                         **S.cpu_latency(models[lab], 720, 1280, th, warm=it_[0], iters=it_[1])})
    cpu_df = pd.DataFrame(rows); cpu_df.to_csv(RES / "stage9_speed_cpu.csv", index=False)
    torch.set_num_threads(os.cpu_count())

    print("\n=== MODEL-ONLY GPU (median ms, FPS) ===")
    print(gpu_df[["model", "resolution", "batch", "precision", "median_ms", "q1_ms", "q3_ms", "fps", "peak_mem_GB"]].round(2).to_string(index=False))
    print("\n=== END-TO-END, batch 1 ===")
    print(e2e[["model", "resolution", "precision", "pre_ms", "gpu_ms", "total_median_ms", "total_q1_ms", "total_q3_ms", "fps"]].round(2).to_string(index=False))
    print("\n=== CPU, FP32, batch 1, 1280x720 ===")
    print(cpu_df.round(1).to_string(index=False))
    h4 = e2e[(e2e.model == "LiteDense A4") & (e2e.resolution == "1280x720")].set_index("precision").fps
    print(f"\nH4 (>= 25 FPS end-to-end at 1280x720, batch 1, T4): FP32 {h4['FP32']:.1f} FPS -> "
          f"{'met' if h4['FP32'] >= 25 else 'NOT met'} | FP16 {h4['FP16']:.1f} FPS")
''')

md("## 7 — Figures")
code(r'''
cx_map = dict(zip(cx.config, cx["GMACs_1280x720"]))
figs = {"fig_seed_strip": F.seed_strip(res), "fig_accuracy_vs_compute": F.accuracy_vs_compute(agg_ex, cx_map)}
if RUN_SPEED:
    figs["fig_fps_end_to_end"] = F.fps_vs_resolution(e2e)
# qualitative: test images at the 10th/50th/90th percentile of TRUE count (rule uses no predictions); seed-1 models
for part in ("A", "B"):
    m_l = load_best(f"main_{part}_A4_s1", PROJECT, DEVICE)[0]
    m_c = load_best(f"main_{part}_C-DM_s1", PROJECT, DEVICE)[0]
    rows = []
    for r in V.pick_examples(manifest, split_def, part):
        img = prep.load_image_rgb(r.img_path)
        rows.append({"image": img, "gt_count": r["count"],
                     "maps": {"LiteDense A4": V.density_of(m_l, img, DEVICE), "CSRNet DM": V.density_of(m_c, img, DEVICE)}})
    figs[f"fig_density_part{part}"] = F.density_panels(rows)
for nm, f in figs.items():
    f.savefig(FIG / f"{nm}.png", dpi=200, bbox_inches="tight"); f.savefig(FIG / f"{nm}.pdf", bbox_inches="tight")
    plt.show()
print("saved:", sorted(p.name for p in FIG.glob("*")))
''')

md("""
## 8 — Package the results

Download `stage9_results.zip` (the path is printed below; it is in `crowd_density_project/results/` on Drive) and upload it in our chat. Also paste the printed tables from sections 1–6. The zip holds the CSV tables, JSON records, per-image predictions and figures. It contains no checkpoints and no images.
""")
code(r'''
import zipfile
out = RES / "stage9_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RES.rglob("*")):
        if f.is_file() and f != out and f.suffix in (".csv", ".json", ".png", ".pdf"):
            z.write(f, f.relative_to(RES).as_posix())
print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB)")
print("STAGE 9 COMPLETE")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage9_Test_Evaluation_and_Speed.ipynb"))
print("written", len(cells), "cells")
