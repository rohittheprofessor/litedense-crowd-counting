"""Main experiment plan (Stage 8): fixed configurations, seeds and priority tiers, plus a resumable queue.

The plan is written once to Drive (plans/main_plan.json) and re-loaded afterwards, so it cannot drift.
Seeds 1-5 are used for reported experiments; seed 0 was used only for protocol selection (Stage 7/7b) and
those runs are never reported as results.
"""
import json
import pathlib
import time

import numpy as np
import pandas as pd

from .common import PROJECT
from . import train as T

# id: (description, model, model_kwargs, loss)
CONFIGS = {
    "A1": ("LiteDense, no context, L2", "litedense", {"context": False}, "l2"),
    "A2": ("LiteDense, context (1,2,3), L2", "litedense", {}, "l2"),
    "A3": ("LiteDense, no context, DM-Count", "litedense", {"context": False}, "dmcount"),
    "A4": ("LiteDense, context (1,2,3), DM-Count [proposed]", "litedense", {}, "dmcount"),
    "A5": ("LiteDense, context (1,2,3) + ECA, DM-Count", "litedense", {"eca": True}, "dmcount"),
    "A6": ("LiteDense, context (1,1,1), DM-Count", "litedense", {"dilations": [1, 1, 1]}, "dmcount"),
    "C-L2": ("CSRNet, L2", "csrnet", {}, "l2"),
    "C-DM": ("CSRNet, DM-Count", "csrnet", {}, "dmcount"),
}
# priority tiers: (tier, part, seeds)
TIERS = [(1, "A", [1, 2, 3]), (2, "B", [1, 2, 3]), (3, "A", [4, 5]), (4, "B", [4, 5])]
EPOCHS = 200


def plan_file(project=PROJECT):
    return pathlib.Path(project) / "plans" / "main_plan.json"


def build_plan(protocol, epochs=EPOCHS):
    """protocol: {'litedense': {'lr_schedule', 'lr'}, 'csrnet': {...}} as saved by Stage 7b."""
    plan = []
    for tier, part, seeds in TIERS:
        for seed in seeds:
            for cid, (desc, model, mkw, loss) in CONFIGS.items():
                p = protocol[model]
                cfg = T.make_config(f"main_{part}_{cid}_s{seed}", part=part, model=model, model_kwargs=mkw, loss=loss,
                                    lr=p["lr"], lr_schedule=p["lr_schedule"], epochs=epochs, val_every=5, seed=seed)
                plan.append({"tier": tier, "config_id": cid, "description": desc, "cfg": cfg})
    return plan


def load_or_create_plan(project=PROJECT):
    f = plan_file(project)
    if f.exists():
        return json.loads(f.read_text()), False
    protocol = json.loads((pathlib.Path(project) / "results" / "selected_protocol.json").read_text())
    for fam in ("litedense", "csrnet"):
        if fam not in protocol:
            raise RuntimeError(f"selected_protocol.json has no entry for {fam}; finish Stage 7b first.")
    plan = build_plan(protocol)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan, indent=1))
    return plan, True


def is_done(cfg, project=PROJECT):
    s = T.run_dir(cfg["name"], project) / "summary.json"
    return s.exists() and json.loads(s.read_text()).get("epochs") == cfg["epochs"]


def status(plan, project=PROJECT):
    rows = []
    for item in plan:
        cfg = item["cfg"]
        log = T.read_log(cfg["name"], project)
        vals = [l for l in log if "val_mae" in l]
        best = min(vals, key=lambda l: l["val_mae"]) if vals else None
        rows.append({"tier": item["tier"], "part": cfg["part"], "config": item["config_id"], "seed": cfg["seed"],
                     "run": cfg["name"], "epochs_done": log[-1]["epoch"] if log else 0, "done": is_done(cfg, project),
                     "best_val_MAE": best["val_mae"] if best else np.nan,
                     "best_val_RMSE": best["val_rmse"] if best else np.nan,
                     "best_epoch": best["epoch"] if best else np.nan,
                     "sec_per_epoch": float(np.mean([l["train_sec"] for l in log[1:]])) if len(log) > 1 else np.nan})
    return pd.DataFrame(rows)


def eta_hours(st):
    """Rough remaining GPU-hours: per (part, model family) mean epoch time from finished work, else a default."""
    default = {("A", "lite"): 8.0, ("A", "csr"): 16.5, ("B", "lite"): 11.0, ("B", "csr"): 23.0}
    rem = 0.0
    for _, r in st[~st.done].iterrows():
        fam = "csr" if r.config.startswith("C") else "lite"
        same = st[(st.part == r.part) & (st.config.str.startswith("C") == (fam == "csr")) & st.sec_per_epoch.notna()]
        spe = float(same.sec_per_epoch.mean()) if len(same) else default[(r.part, fam)]
        rem += (EPOCHS - r.epochs_done) * spe * 1.06 / 3600   # +6% for validation
    return rem


def run_queue(plan, session_minutes, max_tier=4, project=PROJECT, printer=print):
    t0 = time.time()
    for item in plan:
        if item["tier"] > max_tier:
            continue
        cfg = item["cfg"]
        if is_done(cfg, project):
            continue
        left = session_minutes - (time.time() - t0) / 60
        if left < 5:
            printer("Session budget used. Re-run the queue cell (after the setup cells) to continue.")
            return "paused"
        r = T.train(cfg, max_minutes=left, project=project, verbose=False)
        printer(f"[{r['status']}] tier {item['tier']} {cfg['name']}: epoch {r['epoch']}/{cfg['epochs']} | "
                f"best val MAE {r['best']['mae']:.2f} at epoch {r['best']['epoch']}")
        if r["status"] != "finished":
            printer("Paused. Re-run the queue cell (after the setup cells) to continue.")
            return "paused"
    printer(f"QUEUE COMPLETE up to tier {max_tier}")
    return "complete"


# ---------------------------------------------------------------- chunked, unattended execution (e.g. Kaggle)
DEFAULT_RUN_HOURS = {("A", "lite"): 0.45, ("A", "csr"): 0.95, ("B", "lite"): 0.65, ("B", "csr"): 1.35}


def _family(config_id):
    return "csr" if config_id.startswith("C") else "lite"


def est_hours_left(item, st):
    """Estimated GPU-hours to finish a run: measured sec/epoch of the same (part, family) if available, else default."""
    cfg = item["cfg"]
    row = st[st.run == cfg["name"]].iloc[0]
    fam = _family(item["config_id"])
    same = st[(st.part == cfg["part"]) & (st.config.map(_family) == fam) & st.sec_per_epoch.notna()]
    if len(same):
        per_run = float(same.sec_per_epoch.mean()) * cfg["epochs"] * 1.06 / 3600
    else:
        per_run = DEFAULT_RUN_HOURS[(cfg["part"], fam)]
    return per_run * (cfg["epochs"] - row.epochs_done) / cfg["epochs"]


def make_chunks(plan, st, budget_h=9.0):
    """Split the not-yet-finished runs (in plan/tier order) into chunks of at most ~budget_h estimated GPU-hours."""
    chunks, cur, cur_h = [], [], 0.0
    for item in plan:
        if bool(st[st.run == item["cfg"]["name"]].done.iloc[0]):
            continue
        h = est_hours_left(item, st)
        if cur and cur_h + h > budget_h:
            chunks.append({"runs": cur, "est_h": round(cur_h, 2)})
            cur, cur_h = [], 0.0
        cur.append(item["cfg"]["name"]); cur_h += h
    if cur:
        chunks.append({"runs": cur, "est_h": round(cur_h, 2)})
    for k, c in enumerate(chunks, 1):
        c["chunk"] = k
    return chunks


def run_chunk(plan, run_names, hard_limit_h=11.0, safety=1.25, project=PROJECT, printer=print):
    """Run the given runs; never start a run whose estimate would cross hard_limit_h. Returns a report dict."""
    t0 = time.time()
    by_name = {it["cfg"]["name"]: it for it in plan}
    report = {"finished": [], "already_done": [], "not_started": [], "paused": []}
    for name in run_names:
        item = by_name[name]
        cfg = item["cfg"]
        if is_done(cfg, project):
            report["already_done"].append(name); continue
        est = est_hours_left(item, status(plan, project))
        elapsed = (time.time() - t0) / 3600
        if elapsed + est * safety > hard_limit_h:
            printer(f"[skip] {name}: needs ~{est:.2f} h, only {hard_limit_h - elapsed:.2f} h left in this job")
            report["not_started"].append(name); continue
        r = T.train(cfg, max_minutes=(hard_limit_h - elapsed) * 60 - 10, project=project, verbose=False)
        printer(f"[{r['status']}] {name}: epoch {r['epoch']}/{cfg['epochs']} | best val MAE {r['best']['mae']:.2f} "
                f"at epoch {r['best']['epoch']} | job time {(time.time() - t0) / 3600:.2f} h")
        (report["finished"] if r["status"] == "finished" else report["paused"]).append(name)
    report["hours"] = round((time.time() - t0) / 3600, 2)
    return report


def trim_finished(plan, project=PROJECT):
    """Delete last.pt (resume state) of finished runs; best.pt, logs, config and summary are kept."""
    freed = 0
    for item in plan:
        f = T.run_dir(item["cfg"]["name"], project) / "last.pt"
        if f.exists() and is_done(item["cfg"], project):
            freed += f.stat().st_size; f.unlink()
    return freed / 1e6


def package_state(plan, chunks, project=PROJECT, out=None):
    """Zip everything another machine needs to continue the main experiments (no images, no test predictions)."""
    import zipfile
    project = pathlib.Path(project)
    out = pathlib.Path(out or project / "kaggle" / "kaggle_state.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    (project / "plans" / "chunks.json").write_text(json.dumps(chunks, indent=1))
    files = [project / "results" / "dataset_manifest.csv", project / "results" / "selected_protocol.json",
             project / "plans" / "main_plan.json", project / "plans" / "chunks.json", project / "data_raw" / "sha256.txt"]
    files += sorted((project / "splits").glob("*")) + sorted((project / "processed").glob("*"))
    for item in plan:
        rd = T.run_dir(item["cfg"]["name"], project)
        if rd.exists():
            done = is_done(item["cfg"], project)
            files += [f for f in sorted(rd.glob("*")) if f.is_file() and not (done and f.name == "last.pt")
                      and not f.name.endswith(".tmp")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing project files: {missing}")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, f.relative_to(project).as_posix())
    return out, len(files), out.stat().st_size / 1e6


def validation_summary(st):
    """Mean +/- std of best validation MAE over finished seeds (validation only; not a test result)."""
    d = st[st.done]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(["part", "config"]).best_val_MAE
    out = pd.DataFrame({"n_seeds": g.count(), "val_MAE_mean": g.mean().round(2), "val_MAE_std": g.std().round(2)})
    return out.reset_index()
