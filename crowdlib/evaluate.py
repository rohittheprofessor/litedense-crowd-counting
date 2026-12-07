"""Stage 9: gather runs from all machines, evaluate every run ONCE on the test set, aggregate across seeds,
flag collapsed runs (rule fixed BEFORE test evaluation, using validation only), and run the pre-declared tests.

Pre-declared analysis (fixed before any test-set evaluation):
  * Model per run: the checkpoint with the lowest validation MAE (best.pt). No test-based selection of anything.
  * Collapse rule (validation only): a run is 'collapsed' if, on the validation images, its best checkpoint's
    mean predicted count is below 10% of the mean ground-truth count (the model predicts ~nothing).
    Results are reported with all runs AND with collapsed runs excluded, and the collapse rate is reported.
  * Comparisons (seed-level Welch t-tests on test MAE, Holm correction within each part):
      H1  A4 vs C-DM        LiteDense vs CSRNet, both DM-Count (also: MAE ratio A4/C-DM, target <= 1.15)
      H2a A3 vs A1          DM-Count vs L2 without context
      H2b A4 vs A2          DM-Count vs L2 with context
      H2c A4 vs A3          context module vs none (DM-Count)
      H3  A5 vs A4          ECA vs none
      D   A6 vs A4          dilations (1,1,1) vs (1,2,3) at equal parameters
"""
import json
import pathlib
import zipfile

import numpy as np
import pandas as pd
import torch
from scipy import stats

from .analysis import load_best
from .common import PROJECT, subset
from .data import CrowdDataset
from .train import config_hash, evaluate, read_log, run_dir

COMPARISONS = [("H1", "A4", "C-DM"), ("H2a", "A3", "A1"), ("H2b", "A4", "A2"), ("H2c", "A4", "A3"),
               ("H3", "A5", "A4"), ("D", "A6", "A4")]
COLLAPSE_FRACTION = 0.10


# ------------------------------------------------------------------ gather
def gather_zips(zip_dir, project=PROJECT, printer=print):
    """Copy runs/<name>/* from Kaggle runs_chunk*.zip files into project/runs. Refuses conflicting duplicates."""
    zip_dir, project = pathlib.Path(zip_dir), pathlib.Path(project)
    added, same, paused = [], [], []
    for zp in sorted(zip_dir.glob("runs_chunk*.zip")):
        with zipfile.ZipFile(zp) as z:
            names = sorted({n.split("/")[1] for n in z.namelist() if n.startswith("runs/") and n.count("/") >= 2})
            paused += sorted({n.split("/")[1] for n in z.namelist() if n.startswith("runs_paused/")})
            for nm in names:
                cfg_new = json.loads(z.read(f"runs/{nm}/config.json"))
                dest = project / "runs" / nm
                if (dest / "summary.json").exists():
                    cfg_old = json.loads((dest / "config.json").read_text())
                    if cfg_old.get("hash") != cfg_new.get("hash"):
                        raise RuntimeError(f"{nm}: different configs in {zp.name} and on Drive")
                    same.append(nm); continue
                dest.mkdir(parents=True, exist_ok=True)
                for n in z.namelist():
                    if n.startswith(f"runs/{nm}/") and not n.endswith("/"):
                        (dest / pathlib.Path(n).name).write_bytes(z.read(n))
                added.append(nm)
        printer(f"{zp.name}: {len(names)} runs")
    return {"added": added, "already_present": same, "paused_in_zips": paused}


def completeness(plan, project=PROJECT):
    rows = []
    for it in plan:
        rd = run_dir(it["cfg"]["name"], project)
        ok = (rd / "summary.json").exists() and (rd / "best.pt").exists()
        if ok:
            stored = json.loads((rd / "config.json").read_text())
            ok = stored.get("hash") == config_hash(it["cfg"])
        rows.append({"run": it["cfg"]["name"], "part": it["cfg"]["part"], "config": it["config_id"],
                     "seed": it["cfg"]["seed"], "tier": it["tier"], "complete": ok})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation
def _predict(name, manifest, split_def, which, device, project, data_kw, cache_dir):
    f = pathlib.Path(cache_dir) / f"{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    model, cfg, ep = load_best(name, project, device)
    ds = CrowdDataset(manifest, split_def, cfg["part"], which, stride=cfg["stride"], allow_test=(which == "test"),
                      **(data_kw or {}))
    ev = evaluate(model, ds, torch.device(device) if isinstance(device, str) else device, amp=True, num_workers=2)
    df = pd.DataFrame(ev["rows"])
    df.insert(0, "run", name); df["best_epoch"] = ep
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def validation_collapse(plan, manifest, split_def, device="cpu", project=PROJECT, data_kw=None):
    """Collapse flag from VALIDATION predictions of each run's best checkpoint (decided before test evaluation)."""
    cache = pathlib.Path(project) / "results" / "val_predictions"
    rows = []
    for it in plan:
        df = _predict(it["cfg"]["name"], manifest, split_def, "val", device, project, data_kw, cache)
        ratio = df.pred.mean() / df.gt.mean()
        rows.append({"run": it["cfg"]["name"], "val_MAE": (df.pred - df.gt).abs().mean(),
                     "val_pred_to_gt_ratio": ratio, "collapsed": bool(ratio < COLLAPSE_FRACTION)})
    return pd.DataFrame(rows)


def test_evaluation(plan, manifest, split_def, device="cpu", project=PROJECT, data_kw=None, printer=print):
    """Evaluate every run's best checkpoint on its part's test set (per-image predictions cached on Drive)."""
    cache = pathlib.Path(project) / "results" / "test_predictions"
    rows = []
    for i, it in enumerate(plan, 1):
        df = _predict(it["cfg"]["name"], manifest, split_def, "test", device, project, data_kw, cache)
        err = df.pred - df.gt
        rows.append({"run": it["cfg"]["name"], "part": it["cfg"]["part"], "config": it["config_id"],
                     "seed": it["cfg"]["seed"], "test_MAE": float(err.abs().mean()),
                     "test_RMSE": float(np.sqrt((err ** 2).mean())), "n_images": len(df),
                     "best_epoch": int(df.best_epoch.iloc[0])})
        if i % 10 == 0:
            printer(f"  evaluated {i}/{len(plan)}")
    out = pd.DataFrame(rows)
    (pathlib.Path(project) / "results" / "test_eval_record.json").write_text(json.dumps(
        {"runs": out.run.tolist(), "note": "best.pt per run (validation-selected); evaluated once, cached"}, indent=1))
    return out


# ------------------------------------------------------------------ aggregation and tests
def _ci(x, alpha=0.05):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def aggregate(res, exclude_collapsed=False):
    d = res[~res.collapsed] if exclude_collapsed else res
    rows = []
    for (part, cfg), g in d.groupby(["part", "config"]):
        lo, hi = _ci(g.test_MAE)
        rows.append({"part": part, "config": cfg, "n_seeds": len(g),
                     "n_collapsed_all": int(res[(res.part == part) & (res.config == cfg)].collapsed.sum()),
                     "MAE_mean": g.test_MAE.mean(), "MAE_sd": g.test_MAE.std(ddof=1), "MAE_CI95_lo": lo,
                     "MAE_CI95_hi": hi, "RMSE_mean": g.test_RMSE.mean(), "RMSE_sd": g.test_RMSE.std(ddof=1)})
    return pd.DataFrame(rows)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def compare(res, exclude_collapsed=False, comparisons=COMPARISONS):
    d = res[~res.collapsed] if exclude_collapsed else res
    rows = []
    for part in sorted(d.part.unique()):
        block = []
        for hid, a, b in comparisons:
            xa = d[(d.part == part) & (d.config == a)].test_MAE.values
            xb = d[(d.part == part) & (d.config == b)].test_MAE.values
            if len(xa) < 2 or len(xb) < 2:
                block.append({"part": part, "id": hid, "A": a, "B": b, "n_A": len(xa), "n_B": len(xb),
                              "diff": np.nan, "CI95_lo": np.nan, "CI95_hi": np.nan, "p": np.nan})
                continue
            t = stats.ttest_ind(xa, xb, equal_var=False)
            va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
            dof = (va + vb) ** 2 / (va ** 2 / (len(xa) - 1) + vb ** 2 / (len(xb) - 1)) if va + vb > 0 else 1
            h = stats.t.ppf(0.975, dof) * np.sqrt(va + vb)
            diff = xa.mean() - xb.mean()
            block.append({"part": part, "id": hid, "A": a, "B": b, "n_A": len(xa), "n_B": len(xb), "diff": diff,
                          "CI95_lo": diff - h, "CI95_hi": diff + h, "p": float(t.pvalue)})
        ok = [r for r in block if not np.isnan(r["p"])]
        adj = holm([r["p"] for r in ok]) if ok else []
        for r, pa in zip(ok, adj):
            r["p_holm"] = float(pa)
        rows += block
    return pd.DataFrame(rows)


def h1_ratio(res, part="A", n_boot=10000, seed=0):
    """MAE(A4)/MAE(C-DM) with a bootstrap CI over seeds (resampling seeds within each arm)."""
    a = res[(res.part == part) & (res.config == "A4") & ~res.collapsed].test_MAE.values
    b = res[(res.part == part) & (res.config == "C-DM") & ~res.collapsed].test_MAE.values
    if len(a) < 2 or len(b) < 2:
        return None
    rng = np.random.default_rng(seed)
    r = rng.choice(a, (n_boot, len(a))).mean(1) / rng.choice(b, (n_boot, len(b))).mean(1)
    return {"part": part, "ratio": a.mean() / b.mean(), "CI95_lo": float(np.quantile(r, .025)),
            "CI95_hi": float(np.quantile(r, .975)), "target": 1.15}
