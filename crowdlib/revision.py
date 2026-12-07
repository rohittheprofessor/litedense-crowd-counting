"""Revision experiments (added after the first test evaluation; reported as such).

Everything here is fixed BEFORE any revision run exists: the configurations, seeds, priority order, and the
validation-only rules that choose (a) the corrected L2 setting and (b) each new baseline's learning rate.
Kaggle jobs run the queue in priority order, never touch the test set, and save all finished revision runs in one
zip (rev_state_<n>.zip) that the next job restores. Test evaluation happens once, at the end, in the analysis notebook.
"""
import datetime
import hashlib
import json
import math
import pathlib
import shutil
import time
import zipfile

import numpy as np
import pandas as pd

from .common import PROJECT, load_manifest, load_split
from . import train as T

SEEDS = [1, 2, 3, 4, 5]
COLLAPSE_FRACTION = 0.10
L2_FIX_ORDER = ["A2-S100", "A2-SP", "A2-S100SP"]          # tie-break order: simplest change first
BASELINE_LRS = [1e-4, 5e-4]

PROTOCOL = {
    "version": "rev1",
    "written_utc": "2026-10-26",
    "context": "Revision after the first test evaluation; all runs, rules and analyses below are fixed before any "
               "revision run is trained. Test images are used once, in the final analysis notebook.",
    "R1a_l2_collapse": "Part B, LiteDense with context (A2), L2 loss; variants: GT density x100 (A2-S100); softplus "
                       "output (A2-SP); both (A2-S100SP); seeds 1-5; otherwise the main protocol (Adam 1e-4, 200 epochs).",
    "l2_fix_rule": "Among the three variants choose the one with the fewest collapsed seeds (validation mean "
                   "prediction < 10% of mean validation count, best checkpoint), then the lowest mean best-validation "
                   "MAE; remaining ties in the order S100, SP, S100SP.",
    "R1b_l2_rows": "A1, A2 and C-L2 re-run on Parts A and B with the chosen fix (A2 Part B reuses the R1a runs).",
    "R1c_csrnet_long": "C-DM with 400 epochs (cosine schedule over 400 epochs, same learning rate 5e-5), Parts A and B.",
    "R1d_baselines": "MobileCount (re-implemented; 3.40 M parameters) and 1/4-CSRNet (1.02 M) trained with DM-Count "
                     "from scratch. Learning rate per model chosen from {1e-4, 5e-4} (constant) by the best validation "
                     "MAE of a seed-0 Part A run; then Parts A and B, seeds 1-5.",
    "R2_qnrf": "UCF-QNRF resized to a maximum side of 2048 px; 120 of 1201 training images held out for validation "
               "(count-stratified, seed 2026). Configurations: A4, C-DM, C-L2 with the chosen fix, MobileCount (DM-Count, "
               "chosen lr); seeds 1-5; 200 epochs; learning rates as on ShanghaiTech (no retuning).",
    "analysis": "Test MAE/RMSE per run (best validation checkpoint). Seed-level Welch tests with Holm correction "
                "within each new family of comparisons; paired image-level and two-level bootstrap intervals for "
                "ratios. Collapsed runs (same 10% rule) are reported with and without exclusion.",
}
PROTOCOL_SHA = hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()

# model key used for time estimates -> (model name, model kwargs)
LITE_CTX = {}
LITE_NOCTX = {"context": False}


def _cfg(name, part, model, mkw, loss, lkw, lr, sched, epochs, seed):
    return T.make_config(name, part=part, model=model, model_kwargs=dict(mkw), loss=loss, loss_kwargs=dict(lkw),
                         lr=lr, lr_schedule=sched, epochs=epochs, val_every=5, seed=seed)


def _lite(cid):
    return {"A1": LITE_NOCTX, "A2": LITE_CTX, "A4": LITE_CTX}[cid]


def fix_kwargs(fix):
    """(model kwargs extra, loss kwargs) for a chosen L2 fix id."""
    return {"A2-S100": ({}, {"density_scale": 100.0}), "A2-SP": ({"out_act": "softplus"}, {}),
            "A2-S100SP": ({"out_act": "softplus"}, {"density_scale": 100.0})}[fix]


def items(protocol_lr, decisions):
    """The full revision queue in priority order. Items whose prerequisites are not decided yet are returned with
    cfg=None (not runnable yet)."""
    L, C = protocol_lr["litedense"], protocol_lr["csrnet"]
    out = []

    def add(stage, prio, part, cid, cfg, est_key, needs=()):
        out.append({"stage": stage, "priority": prio, "part": part, "config_id": cid, "cfg": cfg, "est_key": est_key,
                    "needs": list(needs)})

    # R1a: L2 collapse study, Part B
    for seed in SEEDS:
        for cid in L2_FIX_ORDER:
            mk, lk = fix_kwargs(cid)
            add("R1a", 1, "B", cid, _cfg(f"rev_R1a_B_{cid}_s{seed}", "B", "litedense", {**LITE_CTX, **mk}, "l2", lk,
                                       L["lr"], L["lr_schedule"], 200, seed), ("B", "litedense"))
    # R1d-a: baseline learning-rate selection (seed 0, Part A, DM-Count) -- never reported as results
    for bid, model, mkw in (("MC-DM", "mobilecount", {}), ("C4-DM", "csrnet", {"width_div": 4, "pretrained": False})):
        for lr in BASELINE_LRS:
            add("R1d-lrsel", 1, "A", bid, _cfg(f"rev_lrsel_A_{bid}_lr{lr:g}_s0", "A", model, mkw, "dmcount", {}, lr,
                                              "constant", 200, 0), ("A", bid))
    # R1d-b: baselines, Parts A and B
    for part in "AB":
        for seed in SEEDS:
            for bid, model, mkw in (("MC-DM", "mobilecount", {}), ("C4-DM", "csrnet", {"width_div": 4, "pretrained": False})):
                lr = decisions.get("baseline_lr", {}).get(bid)
                cfg = None if lr is None else _cfg(f"rev_R1d_{part}_{bid}_s{seed}", part, model, mkw, "dmcount", {}, lr,
                                                    "constant", 200, seed)
                add("R1d", 2, part, bid, cfg, (part, bid), needs=["baseline_lr"])
    # R1b: corrected L2 rows (A2 Part B = the chosen R1a variant, so not repeated)
    fix = decisions.get("l2_fix")
    for part in "AB":
        for seed in SEEDS:
            for cid, model in (("A1", "litedense"), ("A2", "litedense"), ("C-L2", "csrnet")):
                if cid == "A2" and part == "B":
                    continue
                cfg = None
                if fix:
                    mk, lk = fix_kwargs(fix)
                    base = _lite(cid) if model == "litedense" else {}
                    lr, sch = (L["lr"], L["lr_schedule"]) if model == "litedense" else (C["lr"], C["lr_schedule"])
                    cfg = _cfg(f"rev_R1b_{part}_{cid}-FIX_s{seed}", part, model, {**base, **mk}, "l2", lk, lr, sch, 200, seed)
                add("R1b", 3, part, f"{cid}-FIX", cfg, (part, model), needs=["l2_fix"])
    # R1c: CSRNet DM-Count, 400 epochs
    for part in "AB":
        for seed in SEEDS:
            add("R1c", 4, part, "C-DM-400", _cfg(f"rev_R1c_{part}_C-DM-400_s{seed}", part, "csrnet", {}, "dmcount", {},
                                                C["lr"], C["lr_schedule"], 400, seed), (part, "csrnet"))
    # R2: UCF-QNRF
    for seed in SEEDS:
        for cid in ("A4", "C-DM", "C-L2-FIX", "MC-DM"):
            needs, cfg = ["qnrf"], None
            if cid == "A4":
                cfg = _cfg(f"rev_R2_Q_A4_s{seed}", "Q", "litedense", LITE_CTX, "dmcount", {}, L["lr"], L["lr_schedule"], 200, seed)
                est = ("Q", "litedense")
            elif cid == "C-DM":
                cfg = _cfg(f"rev_R2_Q_C-DM_s{seed}", "Q", "csrnet", {}, "dmcount", {}, C["lr"], C["lr_schedule"], 200, seed)
                est = ("Q", "csrnet")
            elif cid == "C-L2-FIX":
                needs.append("l2_fix"); est = ("Q", "csrnet")
                if fix:
                    mk, lk = fix_kwargs(fix)
                    cfg = _cfg(f"rev_R2_Q_C-L2-FIX_s{seed}", "Q", "csrnet", mk, "l2", lk, C["lr"], C["lr_schedule"], 200, seed)
            else:
                needs.append("baseline_lr"); est = ("Q", "MC-DM")
                lr = decisions.get("baseline_lr", {}).get("MC-DM")
                if lr is not None:
                    cfg = _cfg(f"rev_R2_Q_MC-DM_s{seed}", "Q", "mobilecount", {}, "dmcount", {}, lr, "constant", 200, seed)
            add("R2", 5, "Q", cid, cfg, est, needs=needs)
    return out


# seconds per epoch (training + validation share) used until the queue has measured its own runs
DEFAULT_SEC_PER_EPOCH = {("A", "litedense"): 4.6, ("B", "litedense"): 6.8, ("A", "csrnet"): 14.4, ("B", "csrnet"): 19.3,
                         ("A", "MC-DM"): 8.0, ("B", "MC-DM"): 11.0, ("A", "C4-DM"): 8.0, ("B", "C4-DM"): 11.0,
                         ("Q", "litedense"): 30.0, ("Q", "csrnet"): 85.0, ("Q", "MC-DM"): 40.0}


def is_done(cfg, project=PROJECT):
    s = T.run_dir(cfg["name"], project) / "summary.json"
    return s.exists() and json.loads(s.read_text()).get("epochs") == cfg["epochs"]


def _sec_per_epoch(cfg, project):
    log = T.read_log(cfg["name"], project)
    return float(np.mean([l["train_sec"] + l.get("val_sec", 0) for l in log[1:]])) if len(log) > 2 else None


def est_hours(item, queue, project):
    measured = [s for it in queue if it["cfg"] and it["est_key"] == item["est_key"]
                for s in [_sec_per_epoch(it["cfg"], project)] if s]
    spe = float(np.mean(measured)) if measured else DEFAULT_SEC_PER_EPOCH[tuple(item["est_key"])]
    return spe * item["cfg"]["epochs"] / 3600


# ----------------------------------------------------------------------------- decisions (validation only)
def _val_ratio_and_mae(name, project, device):
    from .evaluate import _predict
    df = _predict(name, load_manifest(project), load_split(project), "val", device, project, None,
                  pathlib.Path(project) / "results" / "rev_val_predictions")
    return float(df["pred"].mean() / df["gt"].mean()), float((df["pred"] - df["gt"]).abs().mean())


def decide(project=PROJECT, device="cpu", protocol_lr=None, printer=print):
    """Compute (or reload) the frozen decisions. A decision, once written, is never changed."""
    f = pathlib.Path(project) / "plans" / "revision_decisions.json"
    dec = json.loads(f.read_text()) if f.exists() else {}
    queue = items(protocol_lr, dec)
    changed = False
    if "l2_fix" not in dec:
        r1a = [it for it in queue if it["stage"] == "R1a"]
        if all(is_done(it["cfg"], project) for it in r1a):
            rows = []
            for it in r1a:
                ratio, mae = _val_ratio_and_mae(it["cfg"]["name"], project, device)
                rows.append({"variant": it["config_id"], "seed": it["cfg"]["seed"], "val_ratio": ratio, "val_MAE": mae,
                             "collapsed": ratio < COLLAPSE_FRACTION})
            d = pd.DataFrame(rows)
            agg = d.groupby("variant").agg(collapsed=("collapsed", "sum"), mean_val_MAE=("val_MAE", "mean")).reindex(L2_FIX_ORDER)
            agg["order"] = range(len(agg))
            best = agg.sort_values(["collapsed", "mean_val_MAE", "order"]).index[0]
            dec["l2_fix"] = best
            dec["l2_fix_table"] = d.round(4).to_dict(orient="records")
            dec["l2_fix_decided_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            printer("L2 fix decided from validation:\n" + agg.to_string())
            changed = True
    if "baseline_lr" not in dec:
        sel = [it for it in queue if it["stage"] == "R1d-lrsel"]
        if all(is_done(it["cfg"], project) for it in sel):
            best = {}
            table = []
            for it in sel:
                s = json.loads((T.run_dir(it["cfg"]["name"], project) / "summary.json").read_text())
                table.append({"model": it["config_id"], "lr": it["cfg"]["lr"], "best_val_MAE": s["best_val"]["mae"]})
            t = pd.DataFrame(table)
            for bid, g in t.groupby("model"):
                best[bid] = float(g.sort_values(["best_val_MAE", "lr"]).iloc[0]["lr"])
            dec["baseline_lr"] = best
            dec["baseline_lr_table"] = table
            printer("Baseline learning rates decided from validation: " + json.dumps(best))
            changed = True
    if changed:
        dec["protocol_sha256"] = PROTOCOL_SHA
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dec, indent=1))
    return dec


# ----------------------------------------------------------------------------- queue
def runnable(queue, decisions, qnrf_ready):
    ok = []
    for it in sorted(queue, key=lambda i: i["priority"]):
        if it["cfg"] is None:
            continue
        if "qnrf" in it["needs"] and not qnrf_ready:
            continue
        ok.append(it)
    return ok


def run_queue(project=PROJECT, device=None, protocol_lr=None, hard_limit_h=11.0, safety=1.2, qnrf_ready=False,
              printer=print):
    t0 = time.time()
    report = {"finished": [], "skipped_time": [], "waiting": []}
    tried = set()
    while True:
        dec = decide(project, device or "cpu", protocol_lr, printer)
        queue = items(protocol_lr, dec)
        todo = [it for it in runnable(queue, dec, qnrf_ready) if not is_done(it["cfg"], project)
                and it["cfg"]["name"] not in tried]
        if not todo:
            break
        it = todo[0]
        tried.add(it["cfg"]["name"])
        est = est_hours(it, queue, project)
        left = hard_limit_h - (time.time() - t0) / 3600
        if est * safety > left:
            printer(f"[skip] {it['cfg']['name']}: needs ~{est:.2f} h, {left:.2f} h left")
            report["skipped_time"].append(it["cfg"]["name"])
            continue
        r = T.train(it["cfg"], max_minutes=left * 60 - 10, project=project, device=device, verbose=False)
        printer(f"[{r['status']}] {it['stage']} {it['cfg']['name']}: best val MAE {r['best']['mae']:.2f} at epoch "
                f"{r['best']['epoch']} | job time {(time.time() - t0) / 3600:.2f} h")
        if r["status"] == "finished":
            report["finished"].append(it["cfg"]["name"])
    dec = decide(project, device or "cpu", protocol_lr, printer)
    queue = items(protocol_lr, dec)
    report["waiting"] = [f"{it['stage']} {it['part']} {it['config_id']}" for it in queue if it["cfg"] is None or
                         ("qnrf" in it["needs"] and not qnrf_ready)]
    report["hours"] = round((time.time() - t0) / 3600, 2)
    return report


def progress(project=PROJECT, protocol_lr=None):
    dec = json.loads((pathlib.Path(project) / "plans" / "revision_decisions.json").read_text()) \
        if (pathlib.Path(project) / "plans" / "revision_decisions.json").exists() else {}
    rows = []
    for it in items(protocol_lr, dec):
        rows.append({"stage": it["stage"], "part": it["part"], "config": it["config_id"],
                     "done": bool(it["cfg"] and is_done(it["cfg"], project))})
    d = pd.DataFrame(rows)
    return d.groupby(["stage", "part", "config"], sort=False).done.agg(["sum", "count"]).reset_index()


# ----------------------------------------------------------------------------- state between jobs
def package(project=PROJECT, out=None, job_no=0):
    """One zip with every finished revision run (no resume files), the decisions and the protocol."""
    project = pathlib.Path(project)
    out = pathlib.Path(out or project.parent / f"rev_state_{job_no:02d}.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for rd in sorted((project / "runs").glob("rev_*")):
            if not (rd / "summary.json").exists():
                continue
            for f in sorted(rd.glob("*")):
                if f.name != "last.pt" and not f.name.endswith(".tmp"):
                    z.write(f, f"runs/{rd.name}/{f.name}")
            n += 1
        for f in [project / "plans" / "revision_decisions.json"]:
            if f.exists():
                z.write(f, f"plans/{f.name}")
        z.writestr("plans/revision_protocol.json", json.dumps({**PROTOCOL, "sha256": PROTOCOL_SHA}, indent=1))
        z.writestr("STATE.json", json.dumps({"job": job_no, "finished_runs": n,
                                             "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}))
    return out, n


def restore(zip_paths, project=PROJECT, printer=print):
    """Restore runs and decisions from the newest rev_state zip (the one with the most finished runs)."""
    best, best_n = None, -1
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as z:
            n = json.loads(z.read("STATE.json")).get("finished_runs", 0)
        if n > best_n:
            best, best_n = zp, n
    if best is None:
        printer("No earlier revision state found: starting from the beginning.")
        return 0
    project = pathlib.Path(project)
    with zipfile.ZipFile(best) as z:
        for name in z.namelist():
            if name.startswith("runs/") or name == "plans/revision_decisions.json":
                dest = project / name
                if dest.exists() and name.endswith("config.json"):
                    old, new = json.loads(dest.read_text()), json.loads(z.read(name))
                    if old.get("hash") != new.get("hash"):
                        raise RuntimeError(f"{name}: configuration differs from the restored state")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))
        stored = json.loads(z.read("plans/revision_protocol.json"))
    if stored.get("sha256") != PROTOCOL_SHA:
        raise RuntimeError("The revision protocol in the restored state differs from this code. Stop.")
    printer(f"Restored {best_n} finished revision runs from {pathlib.Path(best).name}")
    return best_n
