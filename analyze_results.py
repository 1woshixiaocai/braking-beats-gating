#!/usr/bin/env python
"""E7: statistical analysis, tables and figures for the SMC 2027 revision.

Usage:
    python analyze_results.py --results results --out results/tables

Reads results/{e1,e3,e4,e5}/*.csv (produced by run_experiments.py) and writes:
  * results/tables/*.tex   LaTeX table bodies (booktabs)
  * results/tables/report.md   human-readable report of all numbers
  * results/figures/fig2_variance_vs_density.png
  * results/figures/fig_exposure_time.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

B = 10000
RNG_SEED = 12345


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def read_stage(results_dir, stage):
    d = Path(results_dir) / stage
    if not d.exists():
        return pd.DataFrame()
    files = sorted(p for p in d.glob("*.csv") if p.is_file())
    if not files:
        return pd.DataFrame()
    dfs = []
    for p in files:
        try:
            df = pd.read_csv(p)
            if len(df):
                dfs.append(df)
        except Exception as e:
            print(f"[warn] cannot read {p}: {e}")
    if not dfs:
        return pd.DataFrame()
    out = pd.concat(dfs, ignore_index=True)
    for c in ["collision", "crash_vehicle", "crash_object", "out_of_road", "arrive_dest", "max_step",
              "steps", "seed", "route_completion", "exposure_time_s", "branch_rear_steps",
              "branch_long_steps", "branch_lat_steps", "branch_none_steps"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def ci_boot(x, n_boot=B, seed=RNG_SEED):
    """Bootstrap 95% CI for the mean of x; returns (mean, lo, hi)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if n == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_boot(a, b, n_boot=B, seed=RNG_SEED):
    """Paired bootstrap on diff = a - b (arrays aligned by seed). Returns diff mean, CI, two-sided p."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    n = len(d)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    if n == 1:
        return float(d[0]), float(d[0]), float(d[0]), 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    dm = d[idx].mean(axis=1)
    lo, hi = float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))
    p = 2.0 * min(float((dm <= 0).mean()), float((dm >= 0).mean()))
    return float(d.mean()), lo, hi, float(min(1.0, p))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def per_seed(df, method):
    sub = df[df["method"] == method]
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby("seed").agg(
        sum_crash=("collision", "sum"),
        mean_crash=("collision", "mean"),
        comp=("route_completion", "mean"),
        exposure=("exposure_time_s", "mean"),
        n_cells=("collision", "size"),
    )
    return g


def fmt_ci(x, d=3):
    m, lo, hi = ci_boot(x)
    if not np.isfinite(m):
        return "--"
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def fmt(x, d=3):
    return "--" if not np.isfinite(x) else f"{x:.{d}f}"


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def build_tables(e1, e3, e4, e5, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    main_df = pd.concat([e1, e4], ignore_index=True) if len(e4) else e1
    report = []
    tex = {}

    # ---- Table I: main comparison (IDM, test seeds)
    report.append("## Table I — IDM baseline vs RASS (test seeds 20-49, 9 cells)\n")
    report.append("| Configuration | Sum collision rate (mean [95% CI]) | Mean completion (mean [95% CI]) |")
    report.append("|---|---|---|")
    rows_tex = []
    t1_methods = [("IDM baseline", "idm"), ("RASS, d=3.0 m", "idm_rass_d30"), ("RASS, d=3.5 m", "idm_rass_d35"), ("RASS, d=4.0 m", "idm_rass_d40")]
    for label, m in t1_methods:
        ps = per_seed(main_df, m)
        if ps.empty:
            report.append(f"| {label} | n/a | n/a |")
            continue
        sc, cp = ps["sum_crash"].values, ps["comp"].values
        report.append(f"| {label} | {fmt_ci(sc)} | {fmt_ci(cp)} |")
        if m == "idm_rass_d40":
            rows_tex.append(f"{label} & \\textbf{{{fmt_ci(sc)}}} & \\textbf{{{fmt_ci(cp)}}} \\\\")
        else:
            rows_tex.append(f"{label} & {fmt_ci(sc)} & {fmt_ci(cp)} \\\\")
    tex["table1_main"] = (
        "\\begin{tabular}{lcc}\n\\toprule\nConfiguration & $\\sum$ collision rate & Mean completion\\\\\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    report.append("\n(Values are mean [95% bootstrap CI over test seeds].)\n")

    # ---- Table II: per-scenario
    report.append("## Table II — Per-scenario comparison (test seeds 20-49; baseline vs RASS 4.0 m)\n")
    report.append("| Map | Density | Crash base | Crash RASS | Comp base | Comp RASS |")
    report.append("|---|---|---|---|---|---|")
    rows_tex = []
    for mp in ["C", "SSS", "X"]:
        for den in [0.1, 0.3, 0.5]:
            cells = []
            for m in ["idm", "idm_rass_d40"]:
                sub = main_df[(main_df["method"] == m) & (main_df["map"] == mp) & (np.isclose(main_df["density"], den))]
                cells.append((sub["collision"].mean(), sub["route_completion"].mean()))
            (cb, pb), (cr, pr) = cells
            report.append(f"| {mp} | {den} | {fmt(cb)} | {fmt(cr)} | {fmt(pb)} | {fmt(pr)} |")
            rows_tex.append(f"{mp} & {den:g} & {fmt(cb)} & {fmt(cr)} & {fmt(pb)} & {fmt(pr)} \\\\")
    tex["table2_per_scenario"] = (
        "\\begin{tabular}{llcccc}\n\\toprule\nMap & Density & Crash$_{\\mathrm{base}}$ & Crash$_{\\mathrm{RASS}}$ & Comp$_{\\mathrm{base}}$ & Comp$_{\\mathrm{RASS}}$\\\\\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # ---- Table III: variants
    report.append("## Table III — Supervisor variants (test seeds 20-49)\n")
    report.append("| Variant | Sum collision rate (mean [95% CI]) | Mean completion (mean [95% CI]) |")
    report.append("|---|---|---|")
    rows_tex = []
    for label, m in [("Baseline (IDM)", "idm"), ("Brake-only", "idm_brake_d35"), ("Conflict-aware (RASS, 3.5 m)", "idm_rass_d35")]:
        ps = per_seed(main_df, m)
        if ps.empty:
            continue
        sc, cp = ps["sum_crash"].values, ps["comp"].values
        report.append(f"| {label} | {fmt_ci(sc)} | {fmt_ci(cp)} |")
        if "RASS" in label:
            rows_tex.append(f"{label} & \\textbf{{{fmt_ci(sc)}}} & \\textbf{{{fmt_ci(cp)}}} \\\\")
        else:
            rows_tex.append(f"{label} & {fmt_ci(sc)} & {fmt_ci(cp)} \\\\")
    tex["table3_variants"] = (
        "\\begin{tabular}{lcc}\n\\toprule\nVariant & $\\sum$ collision rate & Mean completion\\\\\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # ---- Table IV: mechanism diagnostics
    report.append("## Table IV — Mechanism diagnostics (test seeds 20-49; intersections = map X, all densities)\n")
    report.append("| Metric | Baseline | Brake-only | Conflict-aware |")
    report.append("|---|---|---|---|")
    diag_methods = [("idm", "idm", "none"), ("idm_brake_d35", "idm_brake_d35", "brake_only"), ("idm_rass_d35", "idm_rass_d35", "rass")]

    def lateral_share(df, m):
        sub = df[(df["method"] == m) & (df["crash_vehicle"] == 1)]
        if len(sub) == 0:
            return float("nan")
        return float((sub["collision_type"] == "lateral").mean() * 100.0)

    def inter_crash(df, m):
        sub = df[(df["method"] == m)]
        vals = []
        for seed in sorted(sub["seed"].unique()):
            s = sub[(sub["seed"] == seed) & (sub["map"] == "X")]
            if len(s):
                vals.append(s["collision"].mean())
        return np.asarray(vals, float)

    def rear_activation(df, m, sup):
        if sup != "rass":
            return None
        sub = df[df["method"] == m]
        vals = (sub["branch_rear_steps"] / sub["steps"].clip(lower=1) * 100.0).values
        return np.asarray(vals, float)

    rows_tex = []
    diag_rows = []
    # row: sum collision rate
    vals = []
    for m, _, _ in diag_methods:
        ps = per_seed(main_df, m)
        vals.append(fmt_ci(ps["sum_crash"].values) if len(ps) else "--")
    report.append("| Sum collision rate | " + " | ".join(vals) + " |")
    rows_tex.append("$\\sum$ collision rate & " + " & ".join(vals) + " \\\\")
    # row: intersection crash
    vals = []
    for m, _, _ in diag_methods:
        vals.append(fmt_ci(inter_crash(main_df, m)))
    report.append("| Collision rate at intersections (map X) | " + " | ".join(vals) + " |")
    rows_tex.append("Collision rate at intersections & " + " & ".join(vals) + " \\\\")
    # row: exposure time
    vals = []
    for m, _, _ in diag_methods:
        ps = per_seed(main_df, m)
        vals.append(fmt_ci(ps["exposure"].values) if len(ps) else "--")
    report.append("| Exposure time in conflict zone (s) | " + " | ".join(vals) + " |")
    rows_tex.append("Exposure time in conflict zone (s) & " + " & ".join(vals) + " \\\\")
    # row: lateral share
    vals = []
    for m, _, _ in diag_methods:
        v = lateral_share(main_df, m)
        vals.append(fmt(v, 1))
    report.append("| Lateral share of vehicle collisions (%) | " + " | ".join(vals) + " |")
    rows_tex.append("Lateral share of collisions (\\%) & " + " & ".join(vals) + " \\\\")
    # row: rear-branch activation
    vals = []
    for m, _, sup in diag_methods:
        v = rear_activation(main_df, m, sup)
        vals.append("--" if v is None else fmt_ci(v, 2))
    report.append("| Rear-branch activations (% of steps) | " + " | ".join(vals) + " |")
    rows_tex.append("Rear-branch activations (\\%) & " + " & ".join(vals) + " \\\\")
    tex["table4_diagnostics"] = (
        "\\begin{tabular}{lccc}\n\\toprule\nMetric & Baseline & Brake-only & Conflict-aware\\\\\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # ---- Table V: ablation
    report.append("## Table V — Ablations\n### Safety-margin sweep (IDM, test seeds 20-49; Crash = per-episode mean collision)\n")
    report.append("| d_safe (m) | Crash (mean [95% CI]) | Mean completion (mean [95% CI]) |")
    report.append("|---|---|---|")
    rows_a = []
    for d in [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
        m = f"idm_rass_d{int(round(d * 10)):02d}"
        ps = per_seed(main_df, m)
        if ps.empty:
            continue
        mc = ps["mean_crash"].values
        cp = ps["comp"].values
        report.append(f"| {d:.1f} | {fmt_ci(mc)} | {fmt_ci(cp)} |")
        rows_a.append(f"{d:.1f} & {fmt_ci(mc)} & {fmt_ci(cp)} \\\\")
    report.append("\n### Rollout-horizon sweep (IDM, tuning seeds 0-19, d_safe=3.5)\n")
    report.append("| Horizon (s) | Sum collision rate (mean [95% CI]) | Mean completion (mean [95% CI]) |")
    report.append("|---|---|---|")
    rows_b = []
    if len(e3):
        for h in [0.6, 0.9, 1.2, 1.5, 1.8]:
            m = f"idm_rass_h{int(round(h * 10)):02d}"
            ps = per_seed(e3, m)
            if ps.empty:
                continue
            sc = ps["sum_crash"].values
            cp = ps["comp"].values
            report.append(f"| {h:.1f} | {fmt_ci(sc)} | {fmt_ci(cp)} |")
            rows_b.append(f"{h:.1f} & {fmt_ci(sc)} & {fmt_ci(cp)} \\\\")
    tex["table5_ablation"] = (
        "\\begin{tabular}{lcc}\n\\toprule\n$\\dsafe$ (m) & Crash & Mean completion\\\\\n\\midrule\n"
        + "\n".join(rows_a) + "\n\\midrule\nHorizon $H$ (s) & $\\sum$ collision & Mean completion\\\\\n\\midrule\n"
        + "\n".join(rows_b) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # ---- Table VII: base policies
    report.append("## Table VII — RASS across base policies (test seeds 20-49)\n")
    report.append("| Base policy | Sum collision rate (mean [95% CI]) | Mean completion (mean [95% CI]) |")
    report.append("|---|---|---|")
    rows_tex = []
    for label, m in [
        ("Behaviour cloning (MLP)", "bc"),
        ("  + RASS (3.5 m)", "bc_rass_d35"),
        ("  + RASS (4.0 m)", "bc_rass_d40"),
        ("Constant throttle", "ct"),
        ("  + RASS (3.5 m)", "ct_rass_d35"),
        ("  + RASS (4.0 m)", "ct_rass_d40"),
    ]:
        ps = per_seed(main_df, m)
        if ps.empty:
            report.append(f"| {label} | n/a | n/a |")
            continue
        sc, cp = ps["sum_crash"].values, ps["comp"].values
        report.append(f"| {label} | {fmt_ci(sc)} | {fmt_ci(cp)} |")
        if "+ RASS" in label:
            rows_tex.append(f"{label} & \\textbf{{{fmt_ci(sc)}}} & \\textbf{{{fmt_ci(cp)}}} \\\\")
        else:
            rows_tex.append(f"{label} & {fmt_ci(sc)} & {fmt_ci(cp)} \\\\")
    tex["table7_base_policies"] = (
        "\\begin{tabular}{lcc}\n\\toprule\nBase policy & $\\sum$ collision rate & Mean completion\\\\\n\\midrule\n"
        + "\n".join(rows_tex) + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # ---- write tex files
    for name, body in tex.items():
        (out_dir / f"{name}.tex").write_text("% auto-generated by analyze_results.py\n" + body, encoding="utf-8")
    return report, main_df


# ---------------------------------------------------------------------------
# statistical tests, sensitivity summary, variance, e5
# ---------------------------------------------------------------------------
def build_stats(main_df, e3, e5, results_dir, report):
    report.append("\n## Paired bootstrap tests (test seeds 20-49)\n")
    base = per_seed(main_df, "idm")
    for m in ["idm_rass_d35", "idm_rass_d40", "idm_brake_d35"]:
        ps = per_seed(main_df, m)
        if ps.empty or base.empty:
            continue
        common = base.index.intersection(ps.index)
        d1, lo1, hi1, p1 = paired_boot(ps.loc[common, "sum_crash"].values, base.loc[common, "sum_crash"].values)
        d2, lo2, hi2, p2 = paired_boot(ps.loc[common, "comp"].values, base.loc[common, "comp"].values)
        report.append(f"- **{m} vs idm**: ΔΣcrash = {d1:.3f} [{lo1:.3f}, {hi1:.3f}], p={p1:.4g}; "
                      f"Δcompletion = {d2:.3f} [{lo2:.3f}, {hi2:.3f}], p={p2:.4g}")

    # per-cell tests with Holm for rass35 / rass40 vs baseline
    report.append("\n### Per-cell paired tests (collision), Holm-adjusted\n")
    for m in ["idm_rass_d35", "idm_rass_d40"]:
        rows = []
        pvals = []
        for mp in ["SSS", "X", "C"]:
            for den in [0.1, 0.3, 0.5]:
                a = main_df[(main_df["method"] == "idm") & (main_df["map"] == mp) & (np.isclose(main_df["density"], den))].sort_values("seed")
                b = main_df[(main_df["method"] == m) & (main_df["map"] == mp) & (np.isclose(main_df["density"], den))].sort_values("seed")
                merged = pd.merge(a[["seed", "collision"]], b[["seed", "collision"]], on="seed", suffixes=("_b", "_m"))
                d, lo, hi, p = paired_boot(merged["collision_m"].values, merged["collision_b"].values)
                rows.append([mp, den, d, lo, hi, p])
                pvals.append(p)
        adj = holm(pvals)
        report.append(f"**{m}**\n\n| Map | d | Δcrash | 95% CI | raw p | Holm p |\n|---|---|---|---|---|---|")
        for r, pa in zip(rows, adj):
            report.append(f"| {r[0]} | {r[1]} | {r[2]:.3f} | [{r[3]:.3f}, {r[4]:.3f}] | {r[5]:.4g} | {pa:.4g} |")

    # E3 sensitivity summary
    if len(e3):
        report.append("\n## E3 — Sensitivity summary (tuning seeds 0-19)\n")
        report.append("| Method | Sum collision | Mean completion |")
        report.append("|---|---|---|")
        for m in sorted(e3["method"].dropna().unique()):
            ps = per_seed(e3, m)
            if ps.empty:
                continue
            report.append(f"| {m} | {fmt(ps['sum_crash'].mean())} | {fmt(ps['comp'].mean())} |")

    # E3 angle grid pivot
    if len(e3):
        sec = e3[e3["method"].str.contains("_sec")]
        if len(sec):
            report.append("\n### Sector-bound grid (mean collision per cell)\n")
            piv = sec.groupby(["theta_front", "theta_rear"])["collision"].mean().unstack()
            cols = list(piv.columns)
            report.append("| front\\rear | " + " | ".join(f"{c:g}" for c in cols) + " |")
            report.append("|---|" + "---|" * len(cols))
            for idx, row in piv.iterrows():
                report.append(f"| {idx:g} | " + " | ".join("--" if pd.isna(v) else f"{v:.4f}" for v in row.values) + " |")

    # E5
    if len(e5):
        report.append("\n## E5 — Dense-traffic rear-branch stress test (density 0.7, tuning seeds 0-19)\n")
        report.append("| Method | Mean crash | Sum crash (3 maps) | Rear-branch activation (% steps) | Episodes with rear trigger |")
        report.append("|---|---|---|---|---|")
        for m in sorted(e5["method"].unique()):
            sub = e5[e5["method"] == m]
            rear = (sub["branch_rear_steps"] / sub["steps"].clip(lower=1) * 100.0)
            n_rear = int((sub["branch_rear_steps"] > 0).sum())
            report.append(f"| {m} | {sub['collision'].mean():.3f} | {sub.groupby('seed')['collision'].sum().mean():.3f} | {rear.mean():.4f} | {n_rear}/{len(sub)} |")
        report.append("\nIf rear-branch activation is 0 in all runs, either add a dedicated cut-in/tailgating scenario or remove the rear branch from Algorithm 1 and the claims.")

    # E6
    lat = Path(results_dir) / "latency.json"
    if lat.exists():
        d = json.loads(lat.read_text())
        report.append("\n## E6 — CPU latency of one RASS step (synthetic 15-agent state)\n")
        report.append(f"- n={d['n_calls']}, agents={d['n_agents']}, mean={d['mean_ms']:.4f} ms, median={d['median_ms']:.4f} ms, "
                      f"P95={d['p95_ms']:.4f} ms, P99={d['p99_ms']:.4f} ms, max={d['max_ms']:.4f} ms")


def variance_analysis(main_df, results_dir, report):
    sub = main_df[main_df["method"] == "idm"]
    if sub.empty:
        return
    seeds = sorted(sub["seed"].unique())
    # per-cell stats across seeds
    cells = []
    for mp in ["SSS", "X", "C"]:
        for den in [0.1, 0.3, 0.5]:
            s = sub[(sub["map"] == mp) & (np.isclose(sub["density"], den))]
            s = s.sort_values("seed")
            vals = s["route_completion"].values.astype(float)
            if len(vals) < 10:
                continue
            cells.append({
                "map": mp, "density": den, "vals": vals, "seeds": s["seed"].values,
                "std": float(np.std(vals, ddof=1)), "mean": float(vals.mean()),
                "max_dev_mean": float(np.max(np.abs(vals - vals.mean()))),
                "max_dev10": float(np.max(np.abs(vals[:10] - vals[:10].mean()))),
                "std5": float(np.std(vals[:5], ddof=1)),
                "std10": float(np.std(vals[:10], ddof=1)),
            })
    if not cells:
        return
    report.append("\n## Variance analysis (IDM baseline, test seeds; 30 seeds per cell)\n")
    std_by_den = {}
    for den in [0.1, 0.3, 0.5]:
        st = [c["std"] for c in cells if np.isclose(c["density"], den)]
        dev = [c["max_dev_mean"] for c in cells if np.isclose(c["density"], den)]
        std_by_den[den] = float(np.mean(st))
        report.append(f"- density {den}: mean SD of completion across maps = {np.mean(st):.4f}; max single-run deviation (from 30-seed mean) = {np.max(dev):.4f}")
    if std_by_den[0.1] > 0:
        report.append(f"- ratio SD(density 0.5)/SD(0.1) = {std_by_den[0.5] / std_by_den[0.1]:.2f}x")
    # 5 vs 10 seed SD ratios
    ratios = [(c["std5"] / c["std10"], c["map"], c["density"], c["std5"], c["std10"], c["std"]) for c in cells if c["std10"] > 0]
    ratios.sort(key=lambda t: t[0])
    if ratios:
        r, mp, den, s5, s10, s30 = ratios[0]
        report.append(f"- worst 5-vs-10 seed SD estimate: map {mp}, density {den}: {s5:.4f} vs {s10:.4f} ({1/ max(r, 1e-12):.1f}x underestimate); 30-seed SD={s30:.4f}")
        rmax = max(ratios, key=lambda t: t[0])
        report.append(f"- largest overestimate 5-vs-10: map {rmax[1]}, density {rmax[2]}: {rmax[3]:.4f} vs {rmax[4]:.4f}")

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = Path(results_dir) / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        dens = [0.1, 0.3, 0.5]
        sd = [np.mean([c["std"] for c in cells if np.isclose(c["density"], d)]) for d in dens]
        dv = [np.max([c["max_dev_mean"] for c in cells if np.isclose(c["density"], d)]) for d in dens]
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
        axes[0].plot(dens, sd, "o-")
        axes[0].set_xlabel("traffic density"); axes[0].set_ylabel("mean SD of completion"); axes[0].set_title("(a) SD vs density")
        axes[1].plot(dens, dv, "s-")
        axes[1].set_xlabel("traffic density"); axes[1].set_ylabel("max |single run - mean|"); axes[1].set_title("(b) single-run error")
        # per-map points in panel a
        for mp, marker in [("SSS", "^"), ("X", "v"), ("C", "d")]:
            axes[0].scatter([c["density"] for c in cells if c["map"] == mp], [c["std"] for c in cells if c["map"] == mp],
                            marker=marker, alpha=0.5, s=18)
        axes[2].scatter([c["std10"] for c in cells], [c["std5"] for c in cells], s=25)
        lim = max(max(c["std10"] for c in cells), max(c["std5"] for c in cells)) * 1.05
        if lim > 0:
            axes[2].plot([0, lim], [0, lim], "k--", lw=1)
        axes[2].set_xlabel("SD estimate, 10 seeds"); axes[2].set_ylabel("SD estimate, 5 seeds"); axes[2].set_title("(c) 5- vs 10-seed SD")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_variance_vs_density.png", dpi=220)
        plt.close(fig)

        # exposure figure
        if len(main_df):
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            data = []
            labels = []
            for m in ["idm", "idm_brake_d35", "idm_rass_d35"]:
                s = main_df[main_df["method"] == m]["exposure_time_s"].dropna().values
                if len(s):
                    data.append(s); labels.append(m)
            if data:
                ax.boxplot(data, labels=labels, showfliers=False)
                ax.set_ylabel("time in predicted conflict zone (s)")
                fig.tight_layout()
                fig.savefig(fig_dir / "fig_exposure_time.png", dpi=220)
            plt.close(fig)
    except Exception as e:
        report.append(f"\n[warning] figure generation failed: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else Path(args.results) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    e1 = read_stage(args.results, "e1")
    e3 = read_stage(args.results, "e3")
    e4 = read_stage(args.results, "e4")
    e5 = read_stage(args.results, "e5")
    if e1.empty:
        print(f"[analyze] no e1 data found under {args.results}/e1 — run run_experiments.py first")
        return

    report = ["# RASS experiment report (auto-generated)\n"]
    if len(e4):
        report.append(f"BC rows: {len(e4)} (e4). E1 rows: {len(e1)}.")
    tables_report, main_df = build_tables(e1, e3, e4, e5, out_dir)
    report.extend(tables_report)
    build_stats(main_df, e3, e5, args.results, report)
    variance_analysis(main_df, args.results, report)

    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"[analyze] wrote {out_dir / 'report.md'} and table *.tex files")


if __name__ == "__main__":
    main()
