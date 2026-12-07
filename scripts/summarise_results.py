"""Recompute the test-error table of the paper from the per-image test predictions in results/test_predictions.

Each CSV holds one run (one configuration, part and seed): columns run, name, gt, pred, err.
Run MAE = mean |pred - gt| over the test images; RMSE = sqrt(mean (pred - gt)^2).
The table reports mean ± sample standard deviation over seeds, excluding runs flagged as collapsed
(results/stage9_frozen_decisions.json and results/stage9R_*_frozen_decisions.json).

Usage:  python scripts/summarise_results.py  [--check]
With --check the recomputed values are compared with results/stage9R_SH_summary.csv and stage9R_Q_summary.csv.
"""
import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
NAME = re.compile(r"^(main|rev_R\w+?)_([ABQ])_(.+)_s(\d)$")


def collapsed_flags():
    flags = {}
    for f in RES.glob("*frozen_decisions.json"):
        flags.update(json.loads(f.read_text()).get("flags", {}))
    return flags


def per_run():
    rows = []
    for f in sorted((RES / "test_predictions").glob("*.csv")):
        m = NAME.match(f.stem)
        if not m:
            continue
        d = pd.read_csv(f)
        e = d["pred"] - d["gt"]
        rows.append(dict(run=f.stem, part=m.group(2), config=m.group(3), seed=int(m.group(4)),
                         images=len(d), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean())))
    runs = pd.DataFrame(rows)
    runs["collapsed"] = runs["run"].map(collapsed_flags()).fillna(False).astype(bool)
    return runs


def summary(runs):
    ok = runs[~runs.collapsed]
    g = ok.groupby(["part", "config"])
    return pd.DataFrame({"n_seeds": g.size(), "MAE_mean": g.MAE.mean(), "MAE_sd": g.MAE.std(),
                         "RMSE_mean": g.RMSE.mean(), "RMSE_sd": g.RMSE.std()}).reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    runs = per_run()
    s = summary(runs)
    pd.set_option("display.width", 140)
    print(f"{len(runs)} runs, {int(runs.collapsed.sum())} flagged as collapsed (excluded)")
    print(s.round(2).to_string(index=False))
    if a.check:
        ref = pd.concat([pd.read_csv(RES / f) for f in ("stage9R_SH_summary.csv", "stage9R_Q_summary.csv")])
        m = ref.merge(s, on=["part", "config"], suffixes=("_ref", ""))
        diff = max((m.MAE_mean_ref - m.MAE_mean).abs().max(), (m.RMSE_mean_ref - m.RMSE_mean).abs().max())
        print(f"\nchecked {len(m)} rows against the stored summaries; largest difference {diff:.2e}")
        assert diff < 1e-6, "recomputed values differ from the stored summaries"
        print("CHECK OK")
