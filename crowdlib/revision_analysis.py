"""Final analysis of the revision experiments (run once, after every revision run is finished).

Order, as fixed in revision.PROTOCOL: completeness check -> collapse flags from VALIDATION, frozen with a hash ->
one test evaluation per revision run -> tables, comparisons and figures. Main-study runs are not re-evaluated: their
stored Stage 9 test predictions are reused.
"""
import datetime
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

from .common import PROJECT, load_manifest, load_split
from . import revision as R, posthoc as P
from .evaluate import _predict
from .models import build_model, complexity, count_params

FAMILIES = {
    "H2 with corrected L2": [("A3", "A1-FIX"), ("A4", "A2-FIX")],
    "stronger CSRNet": [("A4", "C-DM-400"), ("C-DM-400", "C-DM")],
    "lightweight baselines": [("A4", "MC-DM"), ("A4", "C4-DM")],
}
QNRF_FAMILY = [("A4", "C-DM"), ("A4", "C-L2-FIX"), ("A4", "MC-DM")]


def queue_table(project, protocol_lr):
    dec = json.loads((pathlib.Path(project) / "plans" / "revision_decisions.json").read_text())
    rows = []
    for it in R.items(protocol_lr, dec):
        if it["stage"] == "R1d-lrsel":
            continue                                  # learning-rate selection runs are never reported
        cfg = it["cfg"]
        rows.append({"run": cfg["name"] if cfg else None, "stage": it["stage"], "part": it["part"],
                     "config": it["config_id"], "seed": cfg["seed"] if cfg else None,
                     "done": bool(cfg and R.is_done(cfg, project))})
    t = pd.DataFrame(rows)
    fix = dec["l2_fix"]
    # the chosen R1a variant is the corrected A2 on Part B
    t.loc[(t.stage == "R1a") & (t.config == fix), "analysis_config"] = "A2-FIX"
    t["analysis_config"] = t["analysis_config"].fillna(t["config"])
    return t, dec


def freeze_flags(project, flags):
    f = pathlib.Path(project) / "results" / "stage9R_frozen_decisions.json"
    rec = {"collapse_rule": f"val mean(pred)/mean(gt) < {R.COLLAPSE_FRACTION}", "protocol_sha256": R.PROTOCOL_SHA,
           "flags": {r.run: bool(r.collapsed) for r in flags.itertuples()}}
    digest = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    if f.exists():
        old = json.loads(f.read_text())
        if old["sha256"] != digest:
            raise RuntimeError("Revision collapse flags differ from the frozen record; investigate before using the test set.")
        return old
    existing = sum((pathlib.Path(project) / "results" / "test_predictions" / f"{r}.csv").exists() for r in flags.run)
    rec.update(sha256=digest, frozen_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               revision_test_predictions_existing=int(existing))
    f.write_text(json.dumps(rec, indent=1))
    return rec


def run(project=PROJECT, device="cpu", printer=print, n_boot=10000):
    project = pathlib.Path(project)
    res_dir = project / "results"
    protocol_lr = json.loads((res_dir / "selected_protocol.json").read_text())
    t, dec = queue_table(project, protocol_lr)
    missing = t[~t.done]
    if len(missing):
        printer(missing.to_string(index=False))
        raise SystemExit(f"STOP: {len(missing)} revision runs are not finished. The test set was NOT used.")
    printer(f"Complete: {len(t)}/{len(t)} revision runs | L2 fix chosen on validation: {dec['l2_fix']} | "
            f"baseline learning rates: {dec['baseline_lr']}")
    manifest, split_def = load_manifest(project), load_split(project)

    # 1. collapse flags from validation, frozen before any revision test prediction exists
    rows = []
    for r in t.itertuples():
        df = _predict(r.run, manifest, split_def, "val", device, project, None, res_dir / "val_predictions")
        ratio = float(df["pred"].mean() / df["gt"].mean())
        rows.append({"run": r.run, "val_pred_to_gt_ratio": ratio, "collapsed": ratio < R.COLLAPSE_FRACTION,
                     "val_MAE": float((df["pred"] - df["gt"]).abs().mean())})
    flags = pd.DataFrame(rows)
    frozen = freeze_flags(project, flags)
    printer(f"Revision collapse flags frozen at {frozen['frozen_at_utc']} (revision test predictions existing then: "
            f"{frozen['revision_test_predictions_existing']}); collapsed runs: {int(flags.collapsed.sum())}")

    # 2. one test evaluation per revision run
    per = []
    for i, r in enumerate(t.itertuples(), 1):
        df = _predict(r.run, manifest, split_def, "test", device, project, None, res_dir / "test_predictions")
        err = df["pred"] - df["gt"]
        per.append({"run": r.run, "stage": r.stage, "part": r.part, "config": r.analysis_config, "seed": r.seed,
                    "test_MAE": float(err.abs().mean()), "test_RMSE": float(np.sqrt((err ** 2).mean())), "n_images": len(df)})
        if i % 20 == 0:
            printer(f"  evaluated {i}/{len(t)}")
    rev = pd.DataFrame(per).merge(flags, on="run")
    main = pd.read_csv(res_dir / "stage9_test_per_run.csv")
    main = main.assign(stage="main")[["run", "stage", "part", "config", "seed", "test_MAE", "test_RMSE", "n_images",
                                      "collapsed", "val_MAE", "val_pred_to_gt_ratio"]]
    allr = pd.concat([main, rev], ignore_index=True)
    allr.to_csv(res_dir / "stage9R_test_per_run.csv", index=False)

    out = {}
    # 3. L2 collapse study (Part B)
    r1a = allr[(allr.part == "B") & (allr.config.isin(["A2"] + R.L2_FIX_ORDER + ["A2-FIX"]))].copy()
    r1a["variant"] = np.where(r1a.stage == "main", "A2 (original)", r1a.run.str.extract(r"rev_R1a_B_(.+)_s\d")[0])
    out["l2_collapse_study"] = r1a.groupby("variant").apply(lambda g: pd.Series({
        "seeds": len(g), "collapsed": int(g.collapsed.sum()),
        "test_MAE_all": g.test_MAE.mean(), "test_MAE_excl_collapsed": g[~g.collapsed].test_MAE.mean(),
        "test_MAE_sd_excl": g[~g.collapsed].test_MAE.std(ddof=1)}), include_groups=False).reset_index()

    # 4. per-configuration summary (all reported configurations, main + revision)
    def summ(d):
        ok = d[~d.collapsed]
        return pd.Series({"n_seeds": len(d), "collapsed": int(d.collapsed.sum()), "MAE_mean": ok.test_MAE.mean(),
                          "MAE_sd": ok.test_MAE.std(ddof=1), "RMSE_mean": ok.test_RMSE.mean(), "RMSE_sd": ok.test_RMSE.std(ddof=1)})
    keep = allr[~allr.config.isin(R.L2_FIX_ORDER)]
    out["summary"] = keep.groupby(["part", "config"]).apply(summ, include_groups=False).reset_index()

    # 5. comparisons (two-level bootstrap = main interval; seed-level Welch + Holm within each family and part)
    preds = P.load_predictions(res_dir / "test_predictions", allr.run.tolist())
    excl = set(allr[allr.collapsed].run)

    def M(part, cfg):
        runs = allr[(allr.part == part) & (allr.config == cfg) & ~allr.run.isin(excl)].sort_values("seed").run.tolist()
        return P.matrix(preds, runs)

    cmp_rows = []
    for fam, pairs in list(FAMILIES.items()) + [("UCF-QNRF", QNRF_FAMILY)]:
        for part in (["Q"] if fam == "UCF-QNRF" else ["A", "B"]):
            block = []
            for a, b in pairs:
                o = P.compare(M(part, a), M(part, b), n_boot=n_boot)
                block.append({"family": fam, "part": part, "A": a, "B": b, **o})
            ps = [x.get("seed_p", np.nan) for x in block]
            ok = [i for i, p in enumerate(ps) if not np.isnan(p)]
            adj = P.holm([ps[i] for i in ok]) if ok else []
            for i, pa in zip(ok, adj):
                block[i]["seed_p_holm"] = float(pa)
            cmp_rows += block
    out["comparisons"] = pd.DataFrame(cmp_rows)

    # 6. error by density bin
    bins = []
    for part, cfgs in (("A", ["A4", "C-DM", "C-DM-400", "C-L2-FIX", "MC-DM", "C4-DM"]),
                       ("B", ["A4", "C-DM", "C-DM-400", "C-L2-FIX", "MC-DM", "C4-DM"]),
                       ("Q", ["A4", "C-DM", "C-L2-FIX", "MC-DM"])):
        for c in cfgs:
            b, _ = P.density_bins(manifest, part, M(part, c))
            bins.append(b.assign(part=part, config=c))
    out["density_bins"] = pd.concat(bins, ignore_index=True)

    # 7. complexity of the new models
    cx = []
    for name, model, kw in (("MC-DM", "mobilecount", {}), ("C4-DM", "csrnet", {"width_div": 4, "pretrained": False})):
        m = build_model(model, **kw)
        cx.append({"config": name, "params": count_params(m), "GMACs_1280x720": round(complexity(m, 720, 1280)[1], 3)})
    out["complexity_new"] = pd.DataFrame(cx)

    for k, v in out.items():
        v.to_csv(res_dir / f"stage9R_{k}.csv", index=False)
    return allr, out
