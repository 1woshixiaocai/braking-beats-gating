#!/usr/bin/env python
"""Recompute every number quoted in the honest SMC 2027 rewrite from the CSVs.

Usage: python paper_numbers.py [results_root]
Writes paper_numbers.md and paper_numbers.json next to this script.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
B = 10000
RNG = np.random.default_rng(12345)


def load_stage(name):
    files = [f for f in sorted(glob.glob(str(ROOT / name / "*.csv")))
             if not f.endswith("summary.csv")]
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def per_seed(df):
    g = df.groupby(["method", "seed"])
    out = g.agg(
        sum_crash=("collision", "sum"),
        mean_comp=("route_completion", "mean"),
        mean_crash=("collision", "mean"),
    ).reset_index()
    return out


def ci_mean(x, rng=RNG):
    x = np.asarray(x, float)
    bs = rng.choice(x, size=(B, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_diff(a, b, rng=RNG):
    """a, b: aligned arrays (method A vs method B per seed). Positive = A larger."""
    d = np.asarray(a, float) - np.asarray(b, float)
    obs = float(d.mean())
    idx = rng.integers(0, len(d), size=(B, len(d)))
    bs = d[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2.0 * min((bs <= 0).mean(), (bs >= 0).mean())
    p = float(min(1.0, max(p, 2.0 / (B + 1))))
    return {"delta": obs, "lo": float(lo), "hi": float(hi), "p": p}


def get_seed_table(ps, method):
    s = ps[ps.method == method].set_index("seed").sort_index()
    return s


def contrast(ps, m_a, m_b, rng=RNG):
    a = get_seed_table(ps, m_a)
    b = get_seed_table(ps, m_b)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    return {
        "delta_crash": paired_diff(a.sum_crash.values, b.sum_crash.values, rng),
        "delta_comp": paired_diff(a.mean_comp.values, b.mean_comp.values, rng),
        "delta_perep": paired_diff(a.mean_crash.values, b.mean_crash.values, rng),
    }


def fmt_ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def holm(tests):
    """tests: list of (name, p). Returns dict name -> adjusted p."""
    order = sorted(tests, key=lambda kv: kv[1])
    m = len(order)
    out, run = {}, 0.0
    for i, (name, p) in enumerate(order):
        adj = min(1.0, p * (m - i))
        run = max(run, adj)
        out[name] = run
    return out


def main():
    stages = {st: load_stage(st) for st in ["e1", "e3", "e4", "e5", "s1", "s2", "s3", "bclarge_test"]}
    report = {}
    md = []

    test = pd.concat([stages[k] for k in ["e1", "e4", "s1", "s3", "bclarge_test"] if stages[k] is not None], ignore_index=True)
    ps_test = per_seed(test)
    report["test_methods"] = {}
    md.append("## Test-seed summary (seeds 20-49, 9 cells)")
    md.append("| Method | n | Sum crash [95% CI] | Per-ep crash [95% CI] | Completion [95% CI] |")
    md.append("|---|---|---|---|---|")
    for m, s in ps_test.groupby("method"):
        sc = ci_mean(s.sum_crash.values)
        cp = ci_mean(s.mean_comp.values)
        pe_ci = tuple(v / 9.0 for v in sc)  # nine cells per seed: per-episode rate = sum / 9
        report["test_methods"][m] = {"sum_crash": sc, "per_ep": float(s.mean_crash.mean()),
                                     "per_ep_ci": list(pe_ci), "comp": cp, "n": int(len(s))}
        md.append(f"| {m} | {len(s)} | {fmt_ci(sc)} | {fmt_ci(pe_ci)} | {fmt_ci(cp)} |")

    md.append("\n## Paired contrasts on test seeds (A vs B; negative delta_crash = A fewer collisions)")
    contrasts = [
        ("idm_brake_d20", "idm"),
        ("idm_brake_d25", "idm"),
        ("idm_brake_d30", "idm"),
        ("idm_brake_d35", "idm"),
        ("idm_brake_d40", "idm"),
        ("idm_brake_d45", "idm"),
        ("idm_brake_d50", "idm"),
        ("idm_rass_d30", "idm"),
        ("idm_rass_d35", "idm"),
        ("idm_rass_d40", "idm"),
        ("idm_rass_d45", "idm"),
        ("idm_rass_d50", "idm"),
        ("ct_brake_d35", "ct"),
        ("ct_brake_d40", "ct"),
        ("ct_rass_d35", "ct"),
        ("ct_rass_d40", "ct"),
        ("bc_brake_d35", "bc"),
        ("bc_brake_d40", "bc"),
        ("bc_rass_d35", "bc"),
        ("bc_rass_d40", "bc"),
        ("bclarge_brake35", "bclarge"),
        ("bclarge_brake40", "bclarge"),
        ("bclarge_rass35", "bclarge"),
        ("bclarge_rass40", "bclarge"),
        ("bclarge_brake35", "bclarge_rass35"),
        ("bclarge_brake40", "bclarge_rass40"),
        ("ct_brake_d35", "ct_rass_d35"),
        ("ct_brake_d40", "ct_rass_d40"),
        ("bc_brake_d35", "bc_rass_d35"),
        ("bc_brake_d40", "bc_rass_d40"),
        ("idm_brake_d35", "idm_rass_d35"),
        ("idm_brake_d40", "idm_rass_d40"),
        ("idm_brake_d50", "idm_rass_d50"),
    ]
    report["contrasts"] = {}
    md.append("| A | B | dCrash [95% CI] | p | dComp [95% CI] | p |")
    md.append("|---|---|---|---|---|---|")
    for a, b in contrasts:
        if a not in set(ps_test.method) or b not in set(ps_test.method):
            continue
        c = contrast(ps_test, a, b)
        report["contrasts"][f"{a}_vs_{b}"] = c
        dc, dp = c["delta_crash"], c["delta_comp"]
        md.append(
            f"| {a} | {b} | {dc['delta']:+.3f} [{dc['lo']:+.3f}, {dc['hi']:+.3f}] | {dc['p']:.4f} | "
            f"{dp['delta']:+.3f} [{dp['lo']:+.3f}, {dp['hi']:+.3f}] | {dp['p']:.4f} |"
        )

    # Holm over the pre-specified "supervisor vs own base" family (3 bases x margins);
    # the pass-through gate variants are exploratory and stay outside the family.
    fam = [k for k in report["contrasts"]
           if k.split("_vs_")[1] in ("idm", "ct", "bc", "bclarge") and not k.startswith("gate")]
    if fam:
        hp = holm([(k, report["contrasts"][k]["delta_crash"]["p"]) for k in fam])
        report["holm_primary_crash"] = hp
        md.append("\nHolm-adjusted p (primary family: supervisor vs own base): " +
                  ", ".join(f"{k}={v:.4f}" for k, v in hp.items()))

    # ------------------------------------------------- pass-through gate variants (exploratory)
    # Separate RNG stream and table so the primary numbers above stay bit-identical.
    gate_stages = {st: load_stage(st) for st in ["gateidm_test", "gatebclarge_test"]}
    if all(v is not None for v in gate_stages.values()):
        gps = per_seed(pd.concat([gate_stages[k] for k in sorted(gate_stages)], ignore_index=True))
        base_ps = per_seed(pd.concat(
            [stages[k] for k in ["e1", "s3", "bclarge_test"] if stages[k] is not None], ignore_index=True))
        gps_all = pd.concat([base_ps, gps], ignore_index=True)
        rng_gate = np.random.default_rng(12345)
        report["gate_test_methods"] = {}
        md.append("\n## Pass-through gate variants (test seeds, exploratory)")
        md.append("| Method | n | Sum crash [95% CI] | Per-ep crash | Completion [95% CI] |")
        md.append("|---|---|---|---|---|")
        for m, s in gps.groupby("method"):
            sc = ci_mean(s.sum_crash.values, rng_gate)
            cp = ci_mean(s.mean_comp.values, rng_gate)
            report["gate_test_methods"][m] = {"sum_crash": sc, "per_ep": float(s.mean_crash.mean()),
                                              "comp": cp, "n": int(len(s))}
            md.append(f"| {m} | {len(s)} | {fmt_ci(sc)} | {s.mean_crash.mean():.3f} | {fmt_ci(cp)} |")
        gate_pairs = [
            ("gateidm_gate35", "idm"), ("gateidm_gate40", "idm"),
            ("gateidm_gate35", "idm_brake_d35"), ("gateidm_gate40", "idm_brake_d40"),
            ("gateidm_gate35", "idm_rass_d35"), ("gateidm_gate40", "idm_rass_d40"),
            ("gatebclarge_gate35", "bclarge"), ("gatebclarge_gate40", "bclarge"),
            ("gatebclarge_gate35", "bclarge_brake35"), ("gatebclarge_gate40", "bclarge_brake40"),
            ("gatebclarge_gate35", "bclarge_rass35"), ("gatebclarge_gate40", "bclarge_rass40"),
        ]
        report["gate_contrasts"] = {}
        md.append("\n| A | B | dCrash [95% CI] | p | dComp [95% CI] | p |")
        md.append("|---|---|---|---|---|---|")
        for a, b in gate_pairs:
            c = contrast(gps_all, a, b, rng_gate)
            report["gate_contrasts"][f"{a}_vs_{b}"] = c
            dc, dp = c["delta_crash"], c["delta_comp"]
            md.append(
                f"| {a} | {b} | {dc['delta']:+.3f} [{dc['lo']:+.3f}, {dc['hi']:+.3f}] | {dc['p']:.4f} | "
                f"{dp['delta']:+.3f} [{dp['lo']:+.3f}, {dp['hi']:+.3f}] | {dp['p']:.4f} |"
            )

    # ------------------------------------------------- PPO reinforcement-learning planner (revision extension)
    # Separate RNG stream so the primary and gate numbers above stay bit-identical.
    ppo_stage = load_stage("ppo_test")
    if ppo_stage is not None:
        pps = per_seed(ppo_stage)
        rng_ppo = np.random.default_rng(12345)
        report["ppo_test_methods"] = {}
        md.append("\n## PPO planner (test seeds, added in revision)")
        md.append("| Method | n | Sum crash [95% CI] | Per-ep crash | Completion [95% CI] |")
        md.append("|---|---|---|---|---|")
        for m, s in pps.groupby("method"):
            sc = ci_mean(s.sum_crash.values, rng_ppo)
            cp = ci_mean(s.mean_comp.values, rng_ppo)
            report["ppo_test_methods"][m] = {"sum_crash": sc, "per_ep": float(s.mean_crash.mean()),
                                             "comp": cp, "n": int(len(s))}
            md.append(f"| {m} | {len(s)} | {fmt_ci(sc)} | {s.mean_crash.mean():.3f} | {fmt_ci(cp)} |")
        ppo_pairs = [
            ("ppo_brake35", "ppo"), ("ppo_brake40", "ppo"),
            ("ppo_rass35", "ppo"), ("ppo_rass40", "ppo"),
            ("ppo_aeb", "ppo"), ("ppo_gate35", "ppo"), ("ppo_gate40", "ppo"),
            ("ppo_brake35", "ppo_rass35"), ("ppo_brake40", "ppo_rass40"),
        ]
        report["ppo_contrasts"] = {}
        md.append("\n| A | B | dCrash [95% CI] | p | dComp [95% CI] | p |")
        md.append("|---|---|---|---|---|---|")
        for a, b in ppo_pairs:
            c = contrast(pps, a, b, rng_ppo)
            report["ppo_contrasts"][f"{a}_vs_{b}"] = c
            dc, dp = c["delta_crash"], c["delta_comp"]
            md.append(
                f"| {a} | {b} | {dc['delta']:+.3f} [{dc['lo']:+.3f}, {dc['hi']:+.3f}] | {dc['p']:.4f} | "
                f"{dp['delta']:+.3f} [{dp['lo']:+.3f}, {dp['hi']:+.3f}] | {dp['p']:.4f} |"
            )

    # ---------------------------------------------------------------- diagnostics
    if stages["e1"] is not None:
        e1 = stages["e1"]
        diag = {}
        md.append("\n## Diagnostics (test seeds, e1)")
        md.append("| Metric | idm | idm_brake_d35 | idm_rass_d35 |")
        md.append("|---|---|---|---|")
        rows = {}
        for m in ["idm", "idm_brake_d35", "idm_rass_d35"]:
            s = e1[e1.method == m]
            steps = s.steps.sum()
            trig = s.trigger_steps.sum() / steps * 100
            bl = s.branch_long_steps.sum() / steps * 100
            bt = s.branch_lat_steps.sum() / steps * 100
            br = s.branch_rear_steps.sum() / steps * 100
            exp_steps = s.exposure_steps.mean()
            x = s[s["map"] == "X"]
            rows[m] = {
                "trigger_pct": trig, "branch_long_pct": bl, "branch_lat_pct": bt, "branch_rear_pct": br,
                "active_time_s": float(s.exposure_time_s.mean()),
                "steps_mean": float(s.steps.mean()),
                "trigger_steps_per_ep": float(s.trigger_steps.mean()),
                "x_crash": float(x.collision.mean()),
                "x_comp": float(x.route_completion.mean()),
                "n_ep": int(len(s)),
                "n_collisions": int(s.collision.sum()),
                "n_long": int((s.collision_type == "longitudinal").sum()),
                "n_lat": int((s.collision_type == "lateral").sum()),
                "n_rear": int((s.collision_type == "rear").sum()),
                "lat_share": float((s.collision_type == "lateral").sum() / max(1, s.collision.sum()) * 100),
                "long_share": float((s.collision_type == "longitudinal").sum() / max(1, s.collision.sum()) * 100),
                "rear": float((s.collision_type == "rear").sum() / max(1, s.collision.sum()) * 100),
                "mean_speed": float(s.mean_speed.mean()),
            }
        report["diagnostics"] = rows
        for key, label in [("trigger_pct", "Trigger active (% steps)"), ("branch_long_pct", "Longitudinal-branch (% steps)"),
                           ("branch_lat_pct", "Lateral-branch (% steps)"), ("branch_rear_pct", "Rear-branch (% steps)"),
                           ("active_time_s", "Trigger-active time per ep (s)"), ("steps_mean", "Steps per ep"),
                           ("x_crash", "Collision rate, map X"), ("x_comp", "Completion, map X"),
                           ("n_long", "Collisions classified longitudinal (n)"),
                           ("n_lat", "Collisions classified lateral (n)"),
                           ("lat_share", "Lateral share of collisions (%)")]:
            vals = [f"{rows[m][key]:.3f}" if isinstance(rows[m][key], float) else str(rows[m][key])
                    for m in ["idm", "idm_brake_d35", "idm_rass_d35"]]
            md.append(f"| {label} | " + " | ".join(vals) + " |")

        # per cell table for idm, brake, rass
        md.append("\n### Per-cell collision rate (idm / brake_d35 / rass_d35)")
        md.append("| Map | Density | idm | brake | rass35 |")
        md.append("|---|---|---|---|---|")
        p = {}
        for m in ["idm", "idm_brake_d35", "idm_rass_d35"]:
            p[m] = e1[e1.method == m].pivot_table(index=["map", "density"], values="collision", aggfunc="mean")
        pc = {}
        for m in ["idm", "idm_brake_d35", "idm_rass_d35"]:
            pc[m] = e1[e1.method == m].pivot_table(index=["map", "density"], values="route_completion", aggfunc="mean")
        for idx in p["idm"].index:
            md.append(f"| {idx[0]} | {idx[1]:g} | {p['idm'].loc[idx,'collision']:.3f} | {p['idm_brake_d35'].loc[idx,'collision']:.3f} | {p['idm_rass_d35'].loc[idx,'collision']:.3f} |")

    # ---------------------------------------------------------------- ablations
    if stages["e3"] is not None:
        e3 = stages["e3"]
        ps3 = per_seed(e3)
        md.append("\n## Ablations (tuning seeds 0-19)")
        md.append("| Method | Sum crash | Comp |")
        md.append("|---|---|---|")
        rows = {}
        for m, s in ps3.groupby("method"):
            rows[m] = (float(s.sum_crash.mean()), float(s.mean_comp.mean()))
            md.append(f"| {m} | {s.sum_crash.mean():.3f} | {s.mean_comp.mean():.3f} |")
        report["e3"] = rows
        # sector grid mean collision per cell = sum_crash / 9
        md.append("\n| front\\rear | 120 | 135 | 150 |")
        md.append("|---|---|---|---|")
        for tf in (30, 45, 60):
            vals = [f"{rows.get(f'idm_rass_sec{tf}_{tr}',(float('nan'),))[0]/9:.4f}" for tr in (120, 135, 150)]
            md.append(f"| {tf} | " + " | ".join(vals) + " |")

    # ---------------------------------------------------------------- s2 (brake-only margin sweep on tune seeds)
    if stages["s2"] is not None:
        s2 = stages["s2"]
        ps2 = per_seed(s2)
        md.append("\n## Brake-only margin sweep + baseline (tuning seeds 0-19)")
        md.append("| Method | Sum crash | Per-ep | Comp |")
        md.append("|---|---|---|---|")
        rows2 = {}
        for m, s in ps2.groupby("method"):
            rows2[m] = (float(s.sum_crash.mean()), float(s.mean_crash.mean()), float(s.mean_comp.mean()))
            md.append(f"| {m} | {s.sum_crash.mean():.3f} | {s.mean_crash.mean():.3f} | {s.mean_comp.mean():.3f} |")
        report["s2"] = rows2

    # ---------------------------------------------------------------- E5
    if stages["e5"] is not None:
        e5 = stages["e5"]
        md.append("\n## E5 dense (density 0.7) rear-branch stress test (tune seeds 0-19)")
        md.append("| Method | n | Mean crash | Rear-branch steps/ep | Episodes with rear trigger | Rear-branch share of steps (%) |")
        md.append("|---|---|---|---|---|---|")
        rows5 = {}
        for m, s in e5.groupby("method"):
            n_rear_ep = int((s.branch_rear_steps > 0).sum())
            share = s.branch_rear_steps.sum() / s.steps.sum() * 100
            rows5[m] = {"n": int(len(s)), "crash": float(s.collision.mean()),
                        "rear_ep": n_rear_ep, "rear_share": float(share),
                        "rear_steps": float(s.branch_rear_steps.mean()),
                        "sum_crash3": float(s.groupby("seed").collision.sum().mean())}
            md.append(f"| {m} | {len(s)} | {s.collision.mean():.3f} | {s.branch_rear_steps.mean():.2f} | {n_rear_ep}/{len(s)} | {share:.3f} |")
        report["e5"] = rows5

    # ---------------------------------------------------------------- variance (IDM baseline test)
    if stages["e1"] is not None:
        base = stages["e1"][stages["e1"].method == "idm"]
        # per cell sd across seeds of route_completion, then average over maps at each density
        md.append("\n## Seed variance of route completion (IDM baseline, 30 test seeds)")
        var = {}
        sd_by_cell = base.groupby(["map", "density"])["route_completion"].std(ddof=1).reset_index()
        for d in (0.1, 0.3, 0.5):
            sub = sd_by_cell[sd_by_cell.density == d]
            # max single-seed deviation from 30-seed cell mean
            devs = []
            for (mp, dd), grp in base.groupby(["map", "density"]):
                if abs(dd - d) < 1e-9:
                    devs.append((grp.route_completion - grp.route_completion.mean()).abs().max())
            var[d] = {"mean_sd": float(sub.route_completion.mean()), "max_dev": float(max(devs))}
            md.append(f"- density {d}: mean SD across maps = {sub.route_completion.mean():.4f}; max single-seed deviation = {max(devs):.4f}")
        md.append(f"- SD ratio d=0.5 / d=0.1 = {var[0.5]['mean_sd']/var[0.1]['mean_sd']:.2f}")
        # 5-vs-10 seed SD estimates per cell (draw 1000 subsets seeds 20-29 and 20-24)
        ratios = []
        for (mp, dd), grp in base.groupby(["map", "density"]):
            x = grp.sort_values("seed").route_completion.values
            s10 = np.std(x[:10], ddof=1)
            s5 = np.std(x[:5], ddof=1)
            ratios.append((mp, dd, s5, s10, (s10 / s5 if s5 > 0 else np.inf)))
        worst = max(ratios, key=lambda r: r[4] if np.isfinite(r[4]) else 0)
        md.append(f"- worst 5-vs-10 SD underestimation: {worst[0]}@{worst[1]} s5={worst[2]:.4f} s10={worst[3]:.4f} ratio={worst[4]:.2f}")
        report["variance"] = {"by_density": var, "worst_5v10": worst,
                              "cells": [{"map": r[0], "density": r[1], "sd5": r[2], "sd10": r[3], "ratio": r[4]} for r in ratios]}

    (HERE / "paper_numbers.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (HERE / "paper_numbers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
