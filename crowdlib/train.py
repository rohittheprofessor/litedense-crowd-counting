"""Resumable training engine for free Colab.

* One run = one config (model, loss, part, seed, ...). Its folder on Drive holds config.json, log.jsonl,
  last.pt (full state for resuming), best.pt (model weights with the lowest VALIDATION MAE) and summary.json.
* Calling train() again with the same config resumes from last.pt. The epoch budget may be extended; any other
  config change is refused (a changed config must be a new run name).
* max_minutes lets a call stop cleanly (saving last.pt) before Colab's session limits hit.
* Mixed precision (FP16 autocast + GradScaler) for the forward/backward pass; losses are computed in float32.
* Model selection uses the validation split only. The test set is never touched here.
* GPU training is not bit-for-bit deterministic (cuDNN autotuning); seeds fix initialisation, crop/flip streams
  and data order.
"""
import hashlib
import json
import math
import os
import pathlib
import random
import time

import numpy as np
import torch

from .common import PROJECT
from .data import CrowdDataset, train_collate, worker_init_fn
from .losses import build_loss
from .models import build_model, count_params

HASH_KEYS = ["part", "model", "model_kwargs", "loss", "loss_kwargs", "lr", "weight_decay", "batch_size", "crop",
             "stride", "seed", "amp", "val_start", "val_every", "kernel_version"]

DEFAULTS = dict(part="A", model="litedense", model_kwargs={}, loss="dmcount", loss_kwargs={}, lr=1e-4,
                weight_decay=1e-4, epochs=300, batch_size=8, crop=512, stride=8, seed=0, amp=True,
                val_start=0, val_every=5, ckpt_every=5, num_workers=2, kernel_version="v2")


def make_config(name, **overrides):
    cfg = json.loads(json.dumps(DEFAULTS))
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg.update(overrides)
    cfg["name"] = name
    return cfg


def config_hash(cfg):
    sub = {k: cfg[k] for k in HASH_KEYS}
    return hashlib.sha1(json.dumps(sub, sort_keys=True).encode()).hexdigest()[:12]


def run_dir(name, project=PROJECT):
    return pathlib.Path(project) / "runs" / name


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, dataset, device, amp=True, num_workers=2):
    """Whole-image evaluation, batch size 1. Returns dict with mae, rmse and per-image rows."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers,
                                         collate_fn=lambda b: b[0])
    model.eval()
    rows = []
    for s in loader:
        x = s["image"].unsqueeze(0).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x)
        pred = float(out.float().sum())
        rows.append({"name": s["name"], "gt": s["count"], "pred": pred, "err": pred - s["count"]})
    err = np.array([r["err"] for r in rows])
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())), "rows": rows}


def _save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(cfg, max_minutes=None, project=PROJECT, device=None, data_kw=None, verbose=True):
    data_kw = data_kw or {}
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = run_dir(cfg["name"], project)
    rdir.mkdir(parents=True, exist_ok=True)
    h = config_hash(cfg)
    cfg_file = rdir / "config.json"
    if cfg_file.exists():
        old = json.loads(cfg_file.read_text())
        if old.get("hash") != h:
            raise RuntimeError(f"Run '{cfg['name']}' exists with a different config (hash {old.get('hash')} != {h}). "
                               "Use a new run name.")
    cfg_file.write_text(json.dumps({**cfg, "hash": h}, indent=1))

    from .common import load_manifest, load_split
    manifest = data_kw.pop("manifest", None)
    split_def = data_kw.pop("split_def", None)
    if manifest is None:
        manifest, split_def = load_manifest(project), load_split(project)
    train_ds = CrowdDataset(manifest, split_def, cfg["part"], "train", crop=cfg["crop"], stride=cfg["stride"],
                            seed=cfg["seed"], **data_kw)
    val_ds = CrowdDataset(manifest, split_def, cfg["part"], "val", stride=cfg["stride"], **data_kw)

    seed_everything(cfg["seed"])
    model = build_model(cfg["model"], **cfg["model_kwargs"]).to(device)
    crit = build_loss(cfg["loss"], crop=cfg["crop"], stride=cfg["stride"], **cfg["loss_kwargs"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(); gen.manual_seed(cfg["seed"])
    start_epoch, best, history = 0, {"mae": math.inf, "rmse": math.inf, "epoch": -1}, []

    last = rdir / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        gen.set_state(st["gen"]); torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_rng"])
        random.setstate(st["py_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        start_epoch, best = st["epoch"], st["best"]
        if verbose:
            print(f"Resumed '{cfg['name']}' at epoch {start_epoch} (best val MAE {best['mae']:.2f} @ {best['epoch']})")
    elif verbose:
        print(f"New run '{cfg['name']}' | params {count_params(model):,} | device {device} | AMP {use_amp}")

    loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                                         num_workers=cfg["num_workers"], collate_fn=train_collate,
                                         worker_init_fn=worker_init_fn if cfg["num_workers"] > 0 else None,
                                         generator=gen, persistent_workers=False, pin_memory=device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    def save_last(epoch):
        _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                      "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                      "py_rng": random.getstate(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                      "epoch": epoch, "best": best}, last)

    t_call = time.time()
    status = "running"
    epoch = start_epoch
    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        sums, n_batches, abs_err = {}, 0, 0.0
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(x)
            loss, parts = crit(pred.float(), batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}: {parts}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            n_batches += 1
            sums["loss"] = sums.get("loss", 0.0) + float(loss)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            abs_err += float((pred.detach().float().sum(dim=(1, 2, 3)).cpu() - batch["count"]).abs().mean())
        if device.type == "cuda":
            torch.cuda.synchronize()
        rec = {"epoch": epoch, "train_sec": round(time.time() - t0, 2),
               "train_crop_mae": round(abs_err / max(n_batches, 1), 3),
               **{k: round(v / max(n_batches, 1), 5) for k, v in sums.items()}}
        if epoch >= cfg["val_start"] and (epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]):
            tv = time.time()
            ev = evaluate(model, val_ds, device, amp=use_amp, num_workers=cfg["num_workers"])
            rec.update(val_mae=round(ev["mae"], 3), val_rmse=round(ev["rmse"], 3), val_sec=round(time.time() - tv, 2))
            if ev["mae"] < best["mae"]:
                best = {"mae": ev["mae"], "rmse": ev["rmse"], "epoch": epoch}
                _save_atomic({"model": model.state_dict(), "epoch": epoch, "val": best, "config": cfg}, rdir / "best.pt")
                rec["new_best"] = True
        with open(rdir / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        history.append(rec)
        if verbose:
            v = f" | val MAE {rec['val_mae']:.2f} RMSE {rec['val_rmse']:.2f}{' *' if rec.get('new_best') else ''}" \
                if "val_mae" in rec else ""
            print(f"[{cfg['name']}] epoch {epoch}/{cfg['epochs']} | loss {rec['loss']:.4f} | crop MAE "
                  f"{rec['train_crop_mae']:.2f} | {rec['train_sec']:.0f}s{v}")
        elapsed = (time.time() - t_call) / 60
        if epoch % cfg["ckpt_every"] == 0 or epoch == cfg["epochs"]:
            save_last(epoch)
        if max_minutes is not None and elapsed >= max_minutes and epoch < cfg["epochs"]:
            save_last(epoch)
            status = "paused"
            break
    else:
        status = "finished"
        save_last(epoch)
    if status == "finished" or start_epoch >= cfg["epochs"]:
        status = "finished"
        summary = {"name": cfg["name"], "hash": h, "best_val": best, "epochs": cfg["epochs"],
                   "params": count_params(model),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   "torch": torch.__version__}
        (rdir / "summary.json").write_text(json.dumps(summary, indent=1))
    if verbose:
        print(f"Status: {status} at epoch {epoch} | best val MAE {best['mae']:.2f} (epoch {best['epoch']})")
    return {"status": status, "epoch": epoch, "best": best, "history": history}


def read_log(name, project=PROJECT):
    f = run_dir(name, project) / "log.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
