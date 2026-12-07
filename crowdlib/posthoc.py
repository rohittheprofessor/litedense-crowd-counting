"""Comparison statistics on stored per-image predictions (used for the revision analyses).

For two configurations X and Y on the same test images:
  * seed-level Welch t-test on the per-seed test MAEs (as in the pre-declared analysis), Holm within a family;
  * paired image-level bootstrap: per-image absolute error averaged over seeds, images resampled jointly;
  * two-level bootstrap: seeds resampled within each configuration AND images resampled jointly (paired), which
    reflects both training variability and test-image sampling. Reported as the main interval in the revision.
Ratios MAE(X)/MAE(Y) get the same three treatments (seed-level by bootstrap over seeds).
Density bins: tertiles of the official TRAINING-set counts of the part (no test information).
"""
import pathlib

import numpy as np
import pandas as pd
from scipy import stats


def load_predictions(pred_dir, runs):
    frames = []
    for r in runs:
        f = pathlib.Path(pred_dir) / f"{r}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    d = pd.concat(frames, ignore_index=True)
    d["ae"] = (d["pred"] - d["gt"]).abs()
    return d


def matrix(preds, runs):
    """images x seeds matrix of absolute errors for the given runs (one per seed)."""
    d = preds[preds["run"].isin(runs)]
    m = d.pivot(index="name", columns="run", values="ae").sort_index()
    return m[[r for r in runs if r in m.columns]]


def compare(MA, MB, n_boot=10000, seed=2026):
    """MA, MB: images x seeds matrices on the same images."""
    MA, MB = MA.sort_index(), MB.sort_index()
    assert list(MA.index) == list(MB.index), "different test images"
    xa, xb = MA.values, MB.values
    N, Sa, Sb = xa.shape[0], xa.shape[1], xb.shape[1]
    rng = np.random.default_rng(seed)
    out = {"n_images": N, "n_seeds_A": Sa, "n_seeds_B": Sb, "MAE_A": xa.mean(), "MAE_B": xb.mean()}
    out["diff"], out["ratio"] = out["MAE_A"] - out["MAE_B"], out["MAE_A"] / out["MAE_B"]
    sa_, sb_ = xa.mean(0), xb.mean(0)                    # per-seed MAE
    if Sa >= 2 and Sb >= 2:
        t = stats.ttest_ind(sa_, sb_, equal_var=False)
        va, vb = sa_.var(ddof=1) / Sa, sb_.var(ddof=1) / Sb
        dof = (va + vb) ** 2 / (va ** 2 / (Sa - 1) + vb ** 2 / (Sb - 1)) if va + vb > 0 else 1
        h = stats.t.ppf(0.975, dof) * np.sqrt(va + vb)
        out.update(seed_p=float(t.pvalue), seed_diff_lo=out["diff"] - h, seed_diff_hi=out["diff"] + h)
        rs = rng.choice(sa_, (n_boot, Sa)).mean(1) / rng.choice(sb_, (n_boot, Sb)).mean(1)
        out.update(seed_ratio_lo=np.quantile(rs, .025), seed_ratio_hi=np.quantile(rs, .975))
    idx = rng.integers(0, N, (n_boot, N))
    ea, eb = xa.mean(1), xb.mean(1)
    da, db = ea[idx].mean(1), eb[idx].mean(1)
    q = lambda v: (float(np.quantile(v, .025)), float(np.quantile(v, .975)))
    out["img_diff_lo"], out["img_diff_hi"] = q(da - db)
    out["img_ratio_lo"], out["img_ratio_hi"] = q(da / db)
    ss_a = rng.integers(0, Sa, (n_boot, Sa)); ss_b = rng.integers(0, Sb, (n_boot, Sb))
    ta, tb = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        ii = idx[k]
        ta[k] = xa[ii][:, ss_a[k]].mean(); tb[k] = xb[ii][:, ss_b[k]].mean()
    out["two_level_diff_lo"], out["two_level_diff_hi"] = q(ta - tb)
    out["two_level_ratio_lo"], out["two_level_ratio_hi"] = q(ta / tb)
    out["two_level_p"] = float(min(1.0, 2 * min((ta - tb >= 0).mean(), (ta - tb <= 0).mean())))
    out["informative"] = bool(min(Sa, Sb) >= 3)
    return out


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def density_bins(manifest, part, M, labels=("sparse", "medium", "dense")):
    """MAE per training-count tertile bin; M = images x seeds matrix of absolute errors."""
    tr = manifest[(manifest.part == part) & (manifest.split == "train")]["count"]
    t1, t2 = np.quantile(tr, [1 / 3, 2 / 3])
    te = manifest[(manifest.part == part) & (manifest.split == "test")].set_index("image")["count"]
    lab = pd.cut(te, [-np.inf, t1, t2, np.inf], labels=list(labels))
    rows = []
    for b in labels:
        names = lab[lab == b].index
        sub = M.loc[M.index.isin(names)]
        per_seed = sub.mean(0)
        rows.append({"bin": b, "count_range": f"<= {t1:.0f}" if b == labels[0] else (f"{t1:.0f}-{t2:.0f}" if b == labels[1] else f"> {t2:.0f}"),
                     "n_images": len(sub), "mean_count": float(te.loc[sub.index].mean()), "MAE": float(per_seed.mean()),
                     "MAE_sd_seeds": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else np.nan})
    return pd.DataFrame(rows), lab
