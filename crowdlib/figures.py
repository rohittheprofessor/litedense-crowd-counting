"""Paper figures (static, light mode). Palette: reference categorical slots 1-2 (validated all-pairs for <=3 series),
single-hue sequential ramp for density maps, neutral ink for text, recessive grid, no dual axes."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FAMILY = {"lite": BLUE, "csr": ORANGE}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3ef", BLUE, "#123e74"])
CONFIG_ORDER = ["A1", "A2", "A3", "A4", "A5", "A6", "C-L2", "C-DM"]
LABEL = {"A1": "A1 no ctx, L2", "A2": "A2 ctx, L2", "A3": "A3 no ctx, DM", "A4": "A4 ctx, DM (proposed)",
         "A5": "A5 ctx+ECA, DM", "A6": "A6 ctx(1,1,1), DM", "C-L2": "CSRNet, L2", "C-DM": "CSRNet, DM"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.title.set_color(INK); ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2)


def _fam(cfg):
    return "csr" if cfg.startswith("C") else "lite"


def seed_strip(res, parts=("A", "B"), title_suffix=""):
    """Test MAE per seed for every configuration (small multiples per part). Hollow markers = collapsed runs."""
    fig, axes = plt.subplots(1, len(parts), figsize=(6.2 * len(parts), 4.2), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, part in zip(axes, parts):
        _style(ax)
        d = res[res.part == part]
        cfgs = [c for c in CONFIG_ORDER if c in set(d.config)]
        for i, c in enumerate(cfgs):
            g = d[d.config == c]
            col = FAMILY[_fam(c)]
            ok, bad = g[~g.collapsed], g[g.collapsed]
            jitter = np.linspace(-0.12, 0.12, max(len(g), 1))[:len(ok)]
            ax.scatter(i + jitter, ok.test_MAE, s=36, color=col, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            if len(bad):
                ax.scatter([i] * len(bad), bad.test_MAE, s=40, facecolor="none", edgecolor=col, linewidth=1.5, zorder=3)
                ax.annotate("collapsed", (i, bad.test_MAE.max()), xytext=(6, 0), textcoords="offset points",
                            fontsize=8, color=INK2, va="center")
            if len(ok):
                ax.hlines(ok.test_MAE.mean(), i - 0.28, i + 0.28, color=INK, linewidth=2, zorder=4)
        ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(cfgs, fontsize=9)
        ax.set_ylabel("test MAE (people per image)"); ax.set_title(f"ShanghaiTech Part {part}{title_suffix}", fontsize=11)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="LiteDense variants"),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="CSRNet baselines"),
         plt.Line2D([], [], color=INK, lw=2, label="mean of non-collapsed seeds"),
         plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", color=INK2, label="collapsed run")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def accuracy_vs_compute(agg, complexity_gmacs, parts=("A", "B")):
    """Mean test MAE (+/- 1 sd over seeds) against GMACs at 1280x720, log x. complexity_gmacs: config -> GMACs."""
    fig, axes = plt.subplots(1, len(parts), figsize=(6.2 * len(parts), 4.2), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, part in zip(axes, parts):
        _style(ax)
        d = agg[agg.part == part]
        for r in d.itertuples():
            x = complexity_gmacs.get(r.config)
            if x is None:
                continue
            col = FAMILY[_fam(r.config)]
            ax.errorbar(x, r.MAE_mean, yerr=r.MAE_sd if np.isfinite(r.MAE_sd) else None, fmt="o", ms=7, color=col,
                        mec=SURFACE, mew=1.5, elinewidth=1.2, capsize=0, zorder=3)
            ax.annotate(r.config, (x, r.MAE_mean), xytext=(7, 4), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_xscale("log"); ax.set_xlabel("GMACs per 1280x720 frame (log scale)")
        ax.set_ylabel("test MAE, mean +/- sd over seeds"); ax.set_title(f"Part {part}: accuracy vs compute", fontsize=11)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="LiteDense variants"),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="CSRNet baselines")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fps_vs_resolution(e2e, target_fps=25):
    """End-to-end FPS (batch 1) per resolution; one panel per precision, same y scale. Reference line = target."""
    precs = [p for p in ("FP32", "FP16") if p in set(e2e.precision)]
    fig, axes = plt.subplots(1, len(precs), figsize=(6.0 * len(precs), 4.0), sharey=True, facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    order = ["640x360", "1280x720", "1920x1080"]
    for ax, prec in zip(axes, precs):
        _style(ax)
        d = e2e[e2e.precision == prec]
        for model, col in (("LiteDense A4", BLUE), ("CSRNet", ORANGE)):
            g = d[d.model == model].set_index("resolution").reindex(order).dropna(subset=["fps"])
            xs = [order.index(r) for r in g.index]
            ax.plot(xs, g.fps, color=col, lw=2, marker="o", ms=8, mec=SURFACE, mew=1.5, label=model)
            if len(g):
                ax.annotate(f"{g.fps.iloc[-1]:.0f}", (xs[-1], g.fps.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                            fontsize=8, color=INK2, va="center")
        ax.axhline(target_fps, color=INK2, lw=1, ls="--")
        ax.annotate(f"{target_fps} FPS target", (0, target_fps), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_yscale("log"); ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
        ax.set_xlabel("input resolution"); ax.set_title(f"End-to-end, batch 1, {prec}", fontsize=11)
    axes[0].set_ylabel("frames per second (log scale)")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    return fig


def density_panels(rows):
    """rows: list of dicts with keys image (H,W,3 uint8), gt_count, maps: {label: (density HxW, count)}.
    One row per image: the photo, then each model's predicted density on a shared single-hue scale per row."""
    n_cols = 1 + max(len(r["maps"]) for r in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(3.6 * n_cols, 2.9 * len(rows)), facecolor=SURFACE)
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        axes[i, 0].imshow(r["image"]); axes[i, 0].set_title(f"ground truth: {r['gt_count']:.0f}", fontsize=9, color=INK)
        vmax = max(float(m.max()) for m, _ in r["maps"].values()) or 1.0
        for j, (lab, (m, c)) in enumerate(r["maps"].items(), start=1):
            axes[i, j].imshow(m, cmap=SEQ, vmin=0, vmax=vmax)
            axes[i, j].set_title(f"{lab}: {c:.0f}", fontsize=9, color=INK)
        for a in axes[i]:
            a.axis("off")
    fig.tight_layout()
    return fig
