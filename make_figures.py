#!/usr/bin/env python
"""Generate camera-ready figures for the honest SMC 2027 paper from the CSVs."""
from __future__ import annotations

import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "x" / "results"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

BLUE = "#1f5fa8"
RED = "#c0392b"
GRAY = "#666666"
plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 150,
})


def load(*names):
    dfs = []
    for n in names:
        fs = sorted(glob.glob(str(ROOT / n / "*.csv")))
        if fs:
            dfs.append(pd.concat([pd.read_csv(f) for f in fs], ignore_index=True))
    return pd.concat(dfs, ignore_index=True) if dfs else None


def per_seed(df):
    return df.groupby(["method", "seed"]).agg(
        sum_crash=("collision", "sum"),
        comp=("route_completion", "mean"),
        perep=("collision", "mean"),
    ).reset_index()


def boot_ci(x, rng, B=4000):
    x = np.asarray(x, float)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])


def main():
    test = load("e1", "e4", "s1", "s3")
    ps = per_seed(test)
    rng = np.random.default_rng(7)

    # ---------------------------------------------------------------- Fig margin
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    base = ps[ps.method == "idm"].sum_crash.mean()
    ax.axhline(base, color=GRAY, ls="--", lw=1.0, label="IDM baseline")
    styles = {"rass": (RED, "o", "Conflict-aware gating (RASS)"),
              "brake": (BLUE, "s", "Brake-only")}
    for kind, (col, mk, lab) in styles.items():
        rows = []
        if kind == "rass":
            ms = [f"idm_rass_d{int(d*10):02d}" for d in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)]
        else:
            ms = [f"idm_brake_d{int(round(d*10)):02d}" if d != 3.5 else "idm_brake_d35"
                  for d in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)]
        for d, m in zip((2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0), ms):
            s = ps[ps.method == m]
            if len(s) == 0:
                continue
            lo, hi = boot_ci(s.sum_crash.values, rng)
            rows.append((d, s.sum_crash.mean(), lo, hi))
        if not rows:
            continue
        d, y, lo, hi = map(np.array, zip(*rows))
        ax.plot(d, y, color=col, marker=mk, ms=4, lw=1.4, label=lab)
        ax.fill_between(d, lo, hi, color=col, alpha=0.15, lw=0)
    ax.set_xlabel(r"Safety margin $d_{\mathrm{safe}}$ (m)")
    ax.set_ylabel(r"Summed collision rate $\sum$ (9 cells)")
    ax.set_xlim(1.85, 5.15)
    ax.set_ylim(0.5, 3.35)
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="none", ncol=1)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_margin.png", dpi=300)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig base policies
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15), sharey=False)
    specs = [("idm", "(a) IDM (strong planner)"), ("ct", "(b) Constant throttle"),
             ("bc", "(c) MLP behaviour cloning")]
    cfgs = [("idm_brake_d35", "ct_brake_d35", "bc_brake_d35", "Brake 3.5", BLUE),
            ("idm_brake_d40", "ct_brake_d40", "bc_brake_d40", "Brake 4.0", BLUE),
            ("idm_rass_d35", "ct_rass_d35", "bc_rass_d35", "RASS 3.5", RED),
            ("idm_rass_d40", "ct_rass_d40", "bc_rass_d40", "RASS 4.0", RED)]
    for ax, (bm, title) in zip(axes, specs):
        b = ps[ps.method == bm].set_index("seed").sum_crash
        labels, deltas, lo, hi, cols = [], [], [], [], []
        for i, (mi, mc, mb, lab, col) in enumerate(cfgs):
            m = {"idm": mi, "ct": mc, "bc": mb}[bm]
            if m not in set(ps.method):
                continue
            a = ps[ps.method == m].set_index("seed").sum_crash.reindex(b.index)
            d = (a - b).dropna().values
            obs = d.mean()
            bs = rng.choice(d, size=(4000, len(d)), replace=True).mean(axis=1)
            l, h = np.percentile(bs, [2.5, 97.5])
            labels.append(lab); deltas.append(obs); lo.append(obs - l); hi.append(h - obs); cols.append(col)
        y = np.arange(len(labels))[::-1]
        ax.barh(y, deltas, color=cols, alpha=0.85, height=0.55)
        ax.errorbar(deltas, y, xerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5)
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_title(title)
        ax.set_xlabel(r"$\Delta\sum$ collision vs its base")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(OUT / "fig_policies.png", dpi=300)
    plt.close(fig)

    # ---------------------------------------------------------------- Fig variance
    e1 = load("e1")
    base = e1[e1.method == "idm"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.1))
    dens = np.array([0.1, 0.3, 0.5])
    sds, maxdev = [], []
    for d in dens:
        sd_cells = []
        devs = []
        for (mp, dd), g in base.groupby(["map", "density"]):
            if abs(dd - d) < 1e-9:
                sd_cells.append(g.route_completion.std(ddof=1))
                devs.append((g.route_completion - g.route_completion.mean()).abs().max())
        sds.append(np.mean(sd_cells))
        maxdev.append(np.max(devs))
    ax = axes[0]
    ax.plot(dens, sds, marker="o", color=BLUE, lw=1.4)
    ax.set_xticks([0.1, 0.3, 0.5])
    ax.set_ylim(0.04, 0.26)
    ax.set_xlabel("Traffic density")
    ax.set_ylabel("Mean within-cell SD of\nroute completion")
    ax.set_title("(a) Seed variance vs density")
    ax.text(0.33, 0.238, f"{sds[-1]/sds[0]:.1f}\u00d7", color=GRAY, fontsize=8.5)
    ax = axes[1]
    xs, ys, lbls = [], [], []
    for (mp, dd), g in base.groupby(["map", "density"]):
        x = g.sort_values("seed").route_completion.values
        xs.append(np.std(x[:10], ddof=1))
        ys.append(np.std(x[:5], ddof=1))
        lbls.append(f"{mp}@{dd}")
    mx = max(max(xs), max(ys)) * 1.08
    ax.plot([0, mx], [0, mx], ls="--", color=GRAY, lw=0.9)
    ax.scatter(xs, ys, s=22, color=BLUE, zorder=3)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("SD estimated from 10 seeds")
    ax.set_ylabel("SD estimated from 5 seeds")
    ax.set_title("(b) Five- vs ten-seed SD estimate")
    # worst point annotation
    k = int(np.argmax([max(x / y if y > 0 else 1, y / x if x > 0 else 1) for x, y in zip(xs, ys)]))
    ax.annotate(lbls[k], xy=(xs[k], ys[k]), xytext=(0.33 * mx, 0.06 * mx),
                fontsize=7, color=GRAY, arrowprops=dict(arrowstyle="-", lw=0.6, color=GRAY))
    ax = axes[2]
    ax.bar(["0.1", "0.3", "0.5"], maxdev, color=BLUE, alpha=0.85, width=0.55)
    ax.set_xlabel("Traffic density")
    ax.set_ylabel("Max $|$seed $-$ cell mean$|$")
    ax.set_title("(c) Worst single-run deviation")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(OUT / "fig_variance.png", dpi=300)
    plt.close(fig)
    print("figures written:", [p.name for p in sorted(OUT.glob('*.png'))])
    print("variance sds", sds, "maxdev", maxdev, "worst", lbls[k], xs[k], ys[k])




def make_variance_col():
    """Single-column two-panel version of the variance figure."""
    e1 = load("e1")
    base = e1[e1.method == "idm"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05))
    dens = np.array([0.1, 0.3, 0.5])
    sds = []
    for d in dens:
        sd_cells = []
        for (mp, dd), g in base.groupby(["map", "density"]):
            if abs(dd - d) < 1e-9:
                sd_cells.append(g.route_completion.std(ddof=1))
        sds.append(np.mean(sd_cells))
    ax = axes[0]
    ax.plot(dens, sds, marker="o", color=BLUE, lw=1.4)
    ax.set_xticks([0.1, 0.3, 0.5])
    ax.set_xlabel("Traffic density")
    ax.set_ylabel("Within-cell SD of\nroute completion")
    ax.set_title("(a) SD vs density")
    ax.text(0.30, 0.185, f"{sds[-1]/sds[0]:.1f}\u00d7", color=GRAY, fontsize=8.5)
    ax = axes[1]
    xs, ys, lbls = [], [], []
    for (mp, dd), g in base.groupby(["map", "density"]):
        x = g.sort_values("seed").route_completion.values
        xs.append(np.std(x[:10], ddof=1))
        ys.append(np.std(x[:5], ddof=1))
        lbls.append(f"{mp}@{dd}")
    mx = max(max(xs), max(ys)) * 1.08
    ax.plot([0, mx], [0, mx], ls="--", color=GRAY, lw=0.9)
    ax.scatter(xs, ys, s=18, color=BLUE, zorder=3)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("SD from 10 seeds")
    ax.set_ylabel("SD from 5 seeds")
    ax.set_title("(b) 5- vs 10-seed SD", fontsize=8.3)
    k = int(np.argmax([max(x / y if y > 0 else 1, y / x if x > 0 else 1) for x, y in zip(xs, ys)]))
    ax.annotate(lbls[k], xy=(xs[k], ys[k]), xytext=(0.30 * mx, 0.05 * mx),
                fontsize=6.8, color=GRAY, arrowprops=dict(arrowstyle="-", lw=0.6, color=GRAY))
    fig.tight_layout(pad=0.35, w_pad=0.9)
    fig.savefig(OUT / "fig_variance_col.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)




def make_arch():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.grid(False)
    def box(x0, y0, w, h, text, fc="#e8f0fb", ec=BLUE, fs=6.2, lw=0.7, bold=False):
        p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                           fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=fs,
                weight="bold" if bold else "normal", linespacing=1.25)
    def arrow(p0, p1, text="", fs=5.8, color="#444444", rad=0.0, tx=None, ty=None):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6,
                                     lw=0.7, color=color,
                                     connectionstyle=f"arc3,rad={rad}"))
        if text:
            mx = (p0[0] + p1[0]) / 2 + (tx or 0)
            my = (p0[1] + p1[1]) / 2 + (ty or 0)
            ax.text(mx, my, text, fontsize=fs, color="#333333", ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.3))
    # top row
    box(1, 68, 20, 13, "Base planner\n$\\pi$: $a_t=(\\delta_t,\\tau_t)$", fc="#f2f2f2", ec="#666666")
    box(29, 68, 30, 13, "Kinematic rollout\n$H=1.2$ s, $K=12$ steps", fc="#eaf2fb", ec=BLUE)
    # diamond decision
    cx, cy, dx, dy = 78, 74.5, 11, 9.5
    ax.add_patch(Polygon([[cx - dx, cy], [cx, cy + dy], [cx + dx, cy], [cx, cy - dy]],
                         closed=True, fc="#fff6dd", ec="#c79a1d", lw=0.8))
    ax.text(cx, cy, "$r<d_{\\mathrm{safe}}$?", ha="center", va="center", fontsize=6.0)
    arrow((21, 74.5), (29, 74.5))
    arrow((59, 74.5), (cx - dx, 74.5))
    # no branch: pass through
    box(63, 40, 33, 10, "No: return $a_t$ unchanged", fc="#f2f2f2", ec="#666666", fs=6.0)
    arrow((cx, cy - dy), (79.5, 50), "No", tx=5, ty=2)
    # yes branch: gate
    box(27, 40, 27, 10, "Yes: branch by $|\\beta|$", fc="#fff6dd", ec="#c79a1d", fs=6.0)
    arrow((cx - 3, cy - dy), (47, 50), "Yes", tx=-2, ty=2, rad=-0.15)
    # three branches
    box(1, 12, 29, 15, "Longitudinal\n$|\\beta|<45^\\circ$\n$(0.5\\,\\delta_t,\\,-1)$", fc="#e8f0fb", ec=BLUE)
    box(35, 12, 30, 15, "Lateral\n$45^\\circ\\leq|\\beta|<135^\\circ$\n$(\\delta_t,\\mathrm{max}(\\tau_t,0.25))$", fc="#e7f5ea", ec="#2e7d32")
    box(69, 12, 30, 15, "Rear\n$|\\beta|\\geq135^\\circ$\n$(\\delta_t,\\mathrm{max}(\\tau_t,0.40))$", fc="#e7f5ea", ec="#2e7d32")
    arrow((33, 40), (18, 27.5), rad=0.05)
    arrow((40.5, 40), (48.5, 27.5))
    arrow((48, 40), (81, 27.5), rad=-0.05)
    ax.text(50, 3.5, "Brake-only variant: on any trigger return $(0.5\\,\\delta_t,\\,-1)$ without bearing gating",
            ha="center", va="center", fontsize=5.8, color="#333333",
            bbox=dict(fc="#f7f7f7", ec="#bbbbbb", lw=0.5, pad=1.5))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT / "fig_arch.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
    make_variance_col()
    make_arch()
