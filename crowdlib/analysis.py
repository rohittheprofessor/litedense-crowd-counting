"""Validation analysis: reload best checkpoints, per-image predictions, bootstrap confidence intervals."""
import numpy as np
import pandas as pd
import torch

from .common import PROJECT
from .data import CrowdDataset
from .models import build_model
from .train import evaluate, run_dir


def load_best(name, project=PROJECT, device="cpu"):
    ck = torch.load(run_dir(name, project) / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    kw = dict(cfg["model_kwargs"])
    kw["pretrained"] = False          # weights come from the checkpoint
    model = build_model(cfg["model"], **kw)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck["epoch"]


def predictions(name, manifest, split_def, which="val", project=PROJECT, device="cpu", amp=True, data_kw=None,
                allow_test=False):
    """Per-image predictions of a run's best checkpoint on 'val' (or 'test', only with allow_test=True)."""
    model, cfg, ep = load_best(name, project, device)
    ds = CrowdDataset(manifest, split_def, cfg["part"], which, stride=cfg["stride"], allow_test=allow_test,
                      **(data_kw or {}))
    ev = evaluate(model, ds, torch.device(device) if isinstance(device, str) else device, amp=amp, num_workers=0)
    df = pd.DataFrame(ev["rows"])
    df["abs_err"] = df.err.abs()
    df.attrs.update(run=name, best_epoch=ep, mae=ev["mae"], rmse=ev["rmse"])
    return df


def bootstrap_ci(abs_err, n_boot=10000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for the mean absolute error over images."""
    a = np.asarray(abs_err, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(abs_err_a, abs_err_b, n_boot=10000, seed=0, alpha=0.05):
    """CI for MAE(a) - MAE(b) on the same images (paired), and the share of resamples where a is worse."""
    a = np.asarray(abs_err_a, dtype=np.float64); b = np.asarray(abs_err_b, dtype=np.float64)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)), "p_a_worse": float((means > 0).mean())}
