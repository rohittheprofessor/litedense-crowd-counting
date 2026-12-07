import pathlib
import nbformat as nbf

SRC = pathlib.Path(__file__).resolve().parents[2] / "crowdlib"
FILES = ["__init__.py", "common.py", "density.py", "prep.py", "selftest.py", "data.py", "models.py", "losses.py",
         "train.py", "analysis.py", "experiments.py", "evaluate.py", "speed.py", "figures.py", "qnrf.py", "revision.py",
         "speed_video.py"]
CODE_DIR = "/content/drive/MyDrive/crowd_density_project/code/crowdlib"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
md("""
# Stage 9c (revision) — real-time test on H.264 video, overlapped pipeline, TensorRT

**What it measures (T4, batch 1):** frames come from an H.264 video file and are decoded on the GPU (NVDEC, via torchcodec). They are pre-processed on the GPU and counted with LiteDense A4 or CSRNet (seed-1 Part A models). Three inference back ends: PyTorch FP32, PyTorch FP16, and a TensorRT FP16 engine built from an ONNX export. Two pipelines:
- **sequential:** one frame fully finished before the next starts;
- **overlapped:** the next frames are decoded while the network runs.

As a reference, CPU decoding is also measured.

**Before you start**
1. On Google Drive, create `crowd_density_project/video_src/` and put **one crowd video** in it: any common format, ideally 1080p, at least 20 seconds. Examples are a few FDST test videos (frames in a folder also work), or a clip you recorded yourself. It is used only for timing; no frame is published.
2. **Runtime → Change runtime type → T4 GPU.** Then **Run all**. It takes about 30–45 minutes.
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
md("## 1 — Install the video decoder, ONNX and TensorRT (matching this runtime's CUDA)")
code(r'''
import torch, subprocess, sys
cu = torch.version.cuda or ""
tag = {"13": "cu130", "12": "cu128"}.get(cu.split(".")[0], "cu128")
print("torch", torch.__version__, "| CUDA", cu, "| wheel index", tag)
def pip(*a):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True, text=True)
    print(("ok   " if r.returncode == 0 else "FAIL ") + " ".join(a)); return r.returncode == 0
pip("torchcodec", "--index-url", f"https://download.pytorch.org/whl/{tag}")
pip("onnx", "onnxscript")
TRT_OK = pip(f"tensorrt-cu{cu.split('.')[0]}") or pip("tensorrt")
try:
    import tensorrt; print("TensorRT", tensorrt.__version__)
except Exception as e:
    TRT_OK = False; print("TensorRT not available:", e)
''')
md("## 2 — Video clips: transcode the source to H.264 at 1280×720 and 1920×1080, 30 fps")
code(r'''
import json, os, time, numpy as np, pandas as pd
sys.path.insert(0, "/content/drive/MyDrive/crowd_density_project/code")
import importlib
for n in ["common", "data", "models", "speed", "speed_video", "analysis", "train"]:
    importlib.reload(importlib.import_module(f"crowdlib.{n}"))
from crowdlib import speed_video as V, speed as S
from crowdlib.common import PROJECT
from crowdlib.analysis import load_best
assert torch.cuda.is_available(), "GPU required: Runtime > Change runtime type > T4 GPU"
SRC_DIR = PROJECT / "video_src"; RES = PROJECT / "results"; WORKV = pathlib.Path("/content/video"); WORKV.mkdir(exist_ok=True)
vids = [p for p in sorted(SRC_DIR.glob("*")) if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm")]
frame_dirs = [d for d in sorted(SRC_DIR.glob("*")) if d.is_dir() and any(d.glob("*.jpg"))]
if vids:
    src = vids[0]; src_desc = f"video file {src.name}"
elif frame_dirs:
    d = frame_dirs[0]; jpgs = sorted(d.glob("*.jpg"))
    for k, j in enumerate(jpgs):                      # ffmpeg needs a numbered pattern
        dst = WORKV / "frames" / f"{k:06d}.jpg"; dst.parent.mkdir(exist_ok=True)
        if not dst.exists(): os.symlink(j, dst)
    src = WORKV / "frames" / "%06d.jpg"; src_desc = f"{len(jpgs)} frames from folder {d.name}"
else:
    raise SystemExit(f"STOP: put a crowd video (or a folder of frames) into {SRC_DIR} on Google Drive, then run again.")
clips = {}
for name, (w, h) in {"720p": (1280, 720), "1080p": (1920, 1080)}.items():
    info = V.transcode(src, WORKV / f"clip_{name}.mp4", w, h)
    clips[name] = (WORKV / f"clip_{name}.mp4", h, w, info)
    print(name, info)
''')
md("## 3 — Models and TensorRT engines (counts checked against PyTorch FP32 on 30 frames)")
code(r'''
from torchcodec.decoders import VideoDecoder
models = {"LiteDense A4": load_best("main_A_A4_s1", PROJECT, "cuda")[0], "CSRNet": load_best("main_A_C-DM_s1", PROJECT, "cuda")[0]}
engines, trt_check = {}, []
if TRT_OK:
    for mname, m in models.items():
        for cname, (path, h, w, _) in clips.items():
            onnx_path = WORKV / f"{mname.replace(' ', '_')}_{h}.onnx"
            try:
                how = V.export_onnx(m, h, w, onnx_path)
                eng, trt_ver = V.trt_engine(onnx_path, fp16=True)
                engines[(mname, cname)] = eng
                dec = VideoDecoder(str(path), device="cuda"); prep = V.Prep("cuda", h, w)
                f_trt, f_ref = V.trt_infer(eng), V.torch_infer(m.cuda(), amp=False)
                c_trt = np.array([float(f_trt(prep(dec[i])).sum()) for i in range(30)])
                c_ref = np.array([float(f_ref(prep(dec[i])).sum()) for i in range(30)])
                trt_check.append({"model": mname, "clip": cname, "onnx_export": how, "tensorrt": trt_ver,
                                  "mean_rel_count_diff_pct": float(100 * np.mean(np.abs(c_trt - c_ref) / np.maximum(c_ref, 1e-6)))})
            except Exception as e:
                trt_check.append({"model": mname, "clip": cname, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    print(pd.DataFrame(trt_check).to_string(index=False))
''')
md("## 4 — Timing matrix (warm-up 30 frames, then up to 600 timed frames per setting)")
code(r'''
N = 630
rows = []
for mname, m in models.items():
    m = m.cuda()
    for cname, (path, h, w, info) in clips.items():
        backends = {"PyTorch FP32": V.torch_infer(m, False), "PyTorch FP16": V.torch_infer(m, True)}
        if (mname, cname) in engines:
            backends["TensorRT FP16"] = V.trt_infer(engines[(mname, cname)])
        gpu_dec = lambda p=path: VideoDecoder(str(p), device="cuda")
        cpu_dec = lambda p=path: VideoDecoder(str(p), device="cpu")
        for bname, f in backends.items():
            for mode in ("sequential", "overlapped"):
                torch.cuda.synchronize()
                r = (V.run_sequential(gpu_dec, V.Prep("cuda", h, w), f, N) if mode == "sequential"
                     else V.run_overlapped(gpu_dec, V.Prep("cuda", h, w), f, N, "cuda"))
                rows.append({"model": mname, "clip": cname, "decode": "GPU (NVDEC)", "backend": bname, **r})
                print(rows[-1])
        r = V.run_sequential(cpu_dec, V.Prep("cuda", h, w), backends["PyTorch FP16"], N)      # reference: CPU decoding
        rows.append({"model": mname, "clip": cname, "decode": "CPU", "backend": "PyTorch FP16", **r}); print(rows[-1])
video = pd.DataFrame(rows)
''')
md("## 5 — Save and summarise")
code(r'''
env = S.environment()
env.update(video_source=src_desc, clips={k: v[3] for k, v in clips.items()}, tensorrt_check=trt_check,
           torchcodec=__import__("torchcodec").__version__)
video.to_csv(RES / "stage9c_video_speed.csv", index=False)
(RES / "stage9c_environment.json").write_text(json.dumps(env, indent=1, default=str))
print(json.dumps({k: env[k] for k in ("gpu", "torch", "cuda", "torchcodec")}, indent=1))
print("\n=== H.264 VIDEO, batch 1, T4 (fps = timed frames / wall time) ===")
print(video[["model", "clip", "decode", "backend", "mode", "frames", "fps", "latency_median_ms", "latency_p95_ms", "mean_count"]]
      .round(1).to_string(index=False))
print("STAGE 9c COMPLETE")
''')
nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parents[1] / "Stage9c_Video_TensorRT_Speed.ipynb"))
print("written", len(cells))
