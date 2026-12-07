import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 9b — follow-up speed test: JPEG decoding on the GPU (added after Stage 9)

**Why this exists.** Stage 9 tested the pre-declared real-time goal H4 (≥ 25 FPS end-to-end at 1280×720, batch 1, T4) and it was **not met**: about 35 ms of every frame went to JPEG decoding and resizing on Colab's 2-core CPU. This notebook measures one change only: decode, resize and normalise **on the GPU** (`torchvision.io.decode_jpeg(device="cuda")`). Everything else follows the Stage 9 protocol: same models, same validation frames, same warm-up and number of frames, same timing points.

This test was **decided after seeing the Stage 9 result**, so the paper reports it as a follow-up measurement. H4 stays "not met". Nothing here uses the test set.

**Runtime:** T4 GPU. **Time:** about 10–15 minutes. **Run all**, then paste the printed tables into the chat.
""")
code(r'''
from google.colab import drive
drive.mount("/content/drive")
import sys, json, time, datetime, importlib
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
from crowdlib import speed as S, prep
from crowdlib.common import PROJECT, ensure_extracted, load_manifest, load_split
from crowdlib.analysis import load_best
from crowdlib.data import IMAGENET_MEAN, IMAGENET_STD
import numpy as np, pandas as pd, torch, torchvision
import torch.nn.functional as Fn
from torchvision.io import decode_jpeg, ImageReadMode
pd.set_option("display.width", 250)
assert torch.cuda.is_available(), "GPU required: Runtime > Change runtime type > T4 GPU"
DEV = torch.device("cuda")
RES = PROJECT / "results"
print(torch.cuda.get_device_name(0), "| torch", torch.__version__, "| torchvision", torchvision.__version__)
''')
md("## 1 — Same frames and models as Stage 9")
code(r'''
ensure_extracted()
manifest, split_def = load_manifest(), load_split()
val = manifest[(manifest.part == "A") & manifest.image.isin(split_def["A"]["val"])]
jpegs = S.encode_jpegs([prep.load_image_rgb(p) for p in val.img_path])          # identical to Stage 9 (q90)
models = {"LiteDense A4": load_best("main_A_A4_s1", PROJECT, "cpu")[0],
          "CSRNet": load_best("main_A_C-DM_s1", PROJECT, "cpu")[0]}
MEAN = torch.tensor(IMAGENET_MEAN, device=DEV).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, device=DEV).view(1, 3, 1, 1)
RESOS = {"640x360": (360, 640), "1280x720": (720, 1280), "1920x1080": (1080, 1920)}
print(f"{len(jpegs)} validation frames, mean JPEG size {np.mean([len(j) for j in jpegs]) / 1e3:.0f} kB")
''')
md("""
## 2 — GPU pre-processing, and a check that it gives the same counts

The GPU path must give practically the same counts as the CPU path used in Stage 9. Small differences come from the two resize implementations. The cell stops if the mean difference is more than 2% of the mean count.
""")
code(r'''
def gpu_pre(jb, h, w):
    data = torch.frombuffer(bytearray(jb), dtype=torch.uint8)                      # bytes stay on the host
    img = decode_jpeg(data, mode=ImageReadMode.RGB, device=DEV)                    # (3,H,W) uint8 on the GPU
    x = Fn.interpolate(img.unsqueeze(0).float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return (x / 255.0 - MEAN) / STD

@torch.no_grad()
def counts(model, h, w, gpu):
    model = model.to(DEV).eval(); out = []
    for jb in jpegs:
        x = gpu_pre(jb, h, w) if gpu else S._preprocess(jb, h, w).to(DEV)
        out.append(float(model(x).float().sum()))
    return np.array(out)

rows = []
for lab, m in models.items():
    a, b = counts(m, 720, 1280, gpu=False), counts(m, 720, 1280, gpu=True)
    rows.append({"model": lab, "mean_count_cpu_path": a.mean(), "mean_count_gpu_path": b.mean(),
                 "mean_abs_diff": np.abs(a - b).mean(), "rel_diff_%": 100 * np.abs(a - b).mean() / a.mean()})
eq = pd.DataFrame(rows); print(eq.round(3).to_string(index=False))
assert (eq["rel_diff_%"] < 2).all(), "GPU and CPU pre-processing disagree by more than 2%: stop and send this output"
''')
md("## 3 — End-to-end timing with GPU decoding (Stage 9 protocol)")
code(r'''
@torch.no_grad()
def end_to_end_gpu(model, h, w, amp, warm=20, iters=200, budget_s=30.0):
    model = model.to(DEV).eval(); torch.backends.cudnn.benchmark = True
    def step(jb):
        t0 = time.perf_counter()
        x = gpu_pre(jb, h, w); torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            c = float(model(x).float().sum())                                       # float() forces synchronisation
        t2 = time.perf_counter()
        return t1 - t0, t2 - t1, t2 - t0, c
    warm, iters = S._counts(S._probe(lambda: step(jpegs[0])), warm, iters, budget_s)
    pre, net, tot = [], [], []
    for i in range(warm + iters):
        p, n, t, c = step(jpegs[i % len(jpegs)])
        if i >= warm:
            pre.append(p * 1e3); net.append(n * 1e3); tot.append(t * 1e3)
    med, q1, q3 = S._q(tot)
    return {"pre_ms": S._q(pre)[0], "gpu_ms": S._q(net)[0], "total_median_ms": med, "total_q1_ms": q1,
            "total_q3_ms": q3, "fps": 1000.0 / med, "warm": warm, "iters": iters}

rows = []
for lab, m in models.items():
    for rn, (h, w) in RESOS.items():
        for prec in ("FP32", "FP16"):
            rows.append({"model": lab, "resolution": rn, "precision": prec,
                         **end_to_end_gpu(m, h, w, amp=(prec == "FP16"))})
gpu_e2e = pd.DataFrame(rows)
cpu_e2e = pd.read_csv(RES / "stage9_speed_end_to_end.csv")
cmp = gpu_e2e.merge(cpu_e2e[["model", "resolution", "precision", "pre_ms", "fps"]],
                    on=["model", "resolution", "precision"], suffixes=("", "_stage9_cpu_decode"))
print("=== END-TO-END, batch 1, JPEG decode + resize + normalise ON THE GPU (follow-up) ===")
print(cmp[["model", "resolution", "precision", "pre_ms", "gpu_ms", "total_median_ms", "total_q1_ms", "total_q3_ms",
           "fps", "pre_ms_stage9_cpu_decode", "fps_stage9_cpu_decode", "iters"]].round(2).to_string(index=False))
''')
md("## 4 — Save, clearly labelled as a follow-up")
code(r'''
cmp.to_csv(RES / "stage9b_posthoc_gpu_decode.csv", index=False)
eq.to_csv(RES / "stage9b_posthoc_preprocessing_agreement.csv", index=False)
note = {"status": "post-hoc follow-up, decided after the Stage 9 H4 result (H4 not met); does not replace H4",
        "change": "JPEG decode (torchvision.io.decode_jpeg on CUDA), bilinear antialiased resize and normalisation on GPU",
        "unchanged": "models (seed-1 Part A best.pt), validation frames (JPEG q90), warm-up/iterations rule, timing points",
        "torchvision": torchvision.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "run_at_utc": datetime.datetime.utcnow().isoformat(timespec="seconds")}
(RES / "stage9b_posthoc_note.json").write_text(json.dumps(note, indent=1))
r = cmp[(cmp.model == "LiteDense A4") & (cmp.resolution == "1280x720")].set_index("precision").fps
print(f"Follow-up (not H4): LiteDense A4 end-to-end at 1280x720 with GPU decoding: FP32 {r['FP32']:.1f} FPS, FP16 {r['FP16']:.1f} FPS")
print("STAGE 9b COMPLETE")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage9b_FollowUp_GPU_Decoding.ipynb"))
print("written", len(cells), "cells")
