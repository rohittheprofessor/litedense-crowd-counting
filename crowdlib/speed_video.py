"""Revision speed tests on real video (H.264): GPU decoding (torchcodec/NVDEC), GPU pre-processing, inference with
PyTorch (FP32 / FP16 autocast) or a TensorRT FP16 engine, run either one frame after another ("sequential") or with
decoding overlapped with inference ("overlapped": a producer thread decodes and prepares the next frames on its own
CUDA stream while the main thread runs the network). Batch size 1 throughout; every frame's count is copied back to
the host, which forces synchronisation.
"""
import json
import queue
import subprocess
import threading
import time

import numpy as np
import torch

from .data import IMAGENET_MEAN, IMAGENET_STD


def transcode(src, dst, w, h, fps=30, seconds=30, crf=23):
    """Any video file, or a folder pattern of frames ('dir/%06d.jpg'), -> H.264 MP4 at exactly w x h (letterboxed)."""
    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps}"
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if "%" in str(src):
        cmd += ["-framerate", str(fps)]
    cmd += ["-i", str(src), "-t", str(seconds), "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-g", str(fps), "-pix_fmt", "yuv420p", "-an", str(dst)]
    subprocess.run(cmd, check=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                            "stream=codec_name,width,height,avg_frame_rate,nb_read_frames,bit_rate", "-of", "json", str(dst)],
                           capture_output=True, text=True, check=True)
    return json.loads(probe.stdout)["streams"][0]


class Prep:
    """uint8 CHW frame (on any device) -> normalised float (1,3,h,w) on `device`, resized only if needed."""

    def __init__(self, device, h, w):
        self.device, self.h, self.w = device, h, w
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __call__(self, frame):
        x = frame.to(self.device, non_blocking=True).unsqueeze(0).float()
        if x.shape[-2:] != (self.h, self.w):
            x = torch.nn.functional.interpolate(x, size=(self.h, self.w), mode="bilinear", align_corners=False, antialias=True)
        return (x / 255.0 - self.mean) / self.std


def torch_infer(model, amp):
    model.eval()

    @torch.no_grad()
    def f(x):
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
            return model(x).float()
    return f


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def run_sequential(make_decoder, prep, infer, n_frames, warm=30):
    dec = make_decoder()
    n = min(n_frames, len(dec))
    lat, counts = [], []
    t_start = None
    for i in range(n):
        t0 = time.perf_counter()
        if i == warm:
            t_start = t0
        y = infer(prep(dec[i]))
        c = float(y.sum())                       # host copy = synchronisation point
        if i >= warm:
            lat.append((time.perf_counter() - t0) * 1e3); counts.append(c)
    wall = time.perf_counter() - t_start
    return {"mode": "sequential", "frames": len(lat), "fps": len(lat) / wall, "latency_median_ms": float(np.median(lat)),
            "latency_p95_ms": float(np.percentile(lat, 95)), "mean_count": float(np.mean(counts))}


def run_overlapped(make_decoder, prep, infer, n_frames, device, warm=30, depth=4):
    """Producer thread: decode + pre-process on its own CUDA stream, hand over (tensor, ready-event, t_decode_start).
    Consumer (this thread): wait for the event on the compute stream, run the network, copy the count to the host."""
    dec = make_decoder()
    n = min(n_frames, len(dec))
    q = queue.Queue(maxsize=depth)
    cuda = torch.device(device).type == "cuda"
    stream = torch.cuda.Stream() if cuda else None
    err = []

    def producer():
        try:
            for i in range(n):
                t0 = time.perf_counter()
                if cuda:
                    with torch.cuda.stream(stream):
                        x = prep(dec[i]); ev = torch.cuda.Event(); ev.record(stream)
                else:
                    x, ev = prep(dec[i]), None
                q.put((x, ev, t0))
        except Exception as e:      # surfaced in the consumer
            err.append(e)
        q.put(None)

    th = threading.Thread(target=producer, daemon=True); th.start()
    lat, counts, i, t_start = [], [], 0, None
    while True:
        item = q.get()
        if item is None:
            break
        x, ev, t0 = item
        if i == warm:
            t_start = time.perf_counter()
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
            x.record_stream(torch.cuda.current_stream())
        c = float(infer(x).sum())
        if i >= warm:
            lat.append((time.perf_counter() - t0) * 1e3); counts.append(c)
        i += 1
    th.join()
    if err:
        raise err[0]
    wall = time.perf_counter() - t_start
    return {"mode": "overlapped", "frames": len(lat), "fps": len(lat) / wall, "latency_median_ms": float(np.median(lat)),
            "latency_p95_ms": float(np.percentile(lat, 95)), "mean_count": float(np.mean(counts))}


# ------------------------------------------------------------------------------------------------ ONNX / TensorRT
def export_onnx(model, h, w, path):
    model = model.eval().cpu()
    x = torch.zeros(1, 3, h, w)
    try:
        torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["density"], opset_version=18,
                          dynamo=False)
        return "torchscript exporter"
    except Exception:
        torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["density"], opset_version=18,
                          dynamo=True)
        return "dynamo exporter"


def trt_engine(onnx_path, fp16=True, workspace_gb=2):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):      # required before TensorRT 10, ignored after
        try:
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        except Exception:
            flags = 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
    return engine, trt.__version__


def trt_infer(engine):
    import tensorrt as trt
    ctx = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inp = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    out = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
    y = torch.empty(tuple(engine.get_tensor_shape(out)), dtype=torch.float32, device="cuda")

    def f(x):
        x = x.contiguous()
        ctx.set_tensor_address(inp, x.data_ptr()); ctx.set_tensor_address(out, y.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return y
    return f
