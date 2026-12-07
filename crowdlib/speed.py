"""Stage 9 real-time validation: documented, repeatable latency measurements.

Protocol (reported in the paper):
  * model-only GPU latency: synthetic input already on the GPU, CUDA events, `warm` warm-up iterations then `iters`
    timed iterations, each timed individually; median and inter-quartile range reported; FPS = batch / median.
  * end-to-end, per frame, batch 1: JPEG bytes in memory -> decode (PIL) -> resize to the target resolution ->
    ImageNet normalisation -> host-to-device copy -> forward -> sum of the density map -> Python float (forces a
    GPU sync). Pre-processing (CPU) and GPU parts are timed separately and summed; nothing is overlapped or pipelined.
  * CPU latency: FP32, batch 1, torch.set_num_threads(threads).
  * Precision: FP32, and FP16 via torch.autocast (mixed precision, as in training).
  * cudnn.benchmark = True (fixed-size inputs); the benchmark is re-tuned per input size during warm-up.
"""
import io
import time

import numpy as np
import torch
from PIL import Image

from .data import IMAGENET_MEAN, IMAGENET_STD


def _q(x):
    x = np.asarray(x, float)
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))


@torch.no_grad()
def gpu_latency(model, h, w, batch=1, amp=False, warm=50, iters=300):
    dev = torch.device("cuda")
    model = model.to(dev).eval()
    x = torch.randn(batch, 3, h, w, device=dev)
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warm + iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(x)
        e.record()
        torch.cuda.synchronize()
        if i >= warm:
            times.append(s.elapsed_time(e))
    med, q1, q3 = _q(times)
    return {"median_ms": med, "q1_ms": q1, "q3_ms": q3, "fps": 1000.0 * batch / med,
            "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9}


def encode_jpegs(images_uint8, quality=90):
    out = []
    for im in images_uint8:
        b = io.BytesIO(); Image.fromarray(im).save(b, format="JPEG", quality=quality); out.append(b.getvalue())
    return out


def _preprocess(jpeg, h, w):
    im = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((w, h), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)


@torch.no_grad()
def end_to_end(model, jpegs, h, w, amp=False, warm=20, iters=200):
    dev = torch.device("cuda")
    model = model.to(dev).eval()
    torch.backends.cudnn.benchmark = True
    pre, gpu, tot = [], [], []
    for i in range(warm + iters):
        jb = jpegs[i % len(jpegs)]
        t0 = time.perf_counter()
        x = _preprocess(jb, h, w)
        t1 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            count = float(model(x.to(dev)).float().sum())        # float() forces synchronisation
        t2 = time.perf_counter()
        if i >= warm:
            pre.append((t1 - t0) * 1e3); gpu.append((t2 - t1) * 1e3); tot.append((t2 - t0) * 1e3)
    m, q1, q3 = _q(tot)
    return {"pre_ms": _q(pre)[0], "gpu_ms": _q(gpu)[0], "total_median_ms": m, "total_q1_ms": q1, "total_q3_ms": q3,
            "fps": 1000.0 / m, "last_count": count}


@torch.no_grad()
def cpu_latency(model, h, w, threads, warm=3, iters=15):
    torch.set_num_threads(threads)
    model = model.to("cpu").eval()
    x = torch.randn(1, 3, h, w)
    times = []
    for i in range(warm + iters):
        t0 = time.perf_counter(); model(x); t1 = time.perf_counter()
        if i >= warm:
            times.append((t1 - t0) * 1e3)
    med, q1, q3 = _q(times)
    return {"median_ms": med, "q1_ms": q1, "q3_ms": q3, "fps": 1000.0 / med, "threads": threads}


def environment():
    import platform
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "python": platform.python_version(), "cpu": platform.processor() or platform.machine()}
    try:
        with open("/proc/cpuinfo") as f:
            names = [l.split(":", 1)[1].strip() for l in f if l.startswith("model name")]
        env["cpu"], env["cpu_threads_visible"] = names[0], len(names)
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, gpu_mem_GB=round(p.total_memory / 1e9, 1))
        try:
            import subprocess
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    return env
