#!/usr/bin/env python
"""Evaluate a learned planner (PPO or BC) with supervisor variants.

Examples:
    # validation seeds 50-69, bare planner only (for model selection)
    python run_planner_eval.py --base ppo --model models/ppo.zip --tag ppo --split val --supervisors none

    # held-out test seeds 20-49, all supervisor variants
    python run_planner_eval.py --base ppo --model models/ppo.zip --tag ppo --split test \
        --supervisors none,brake35,brake40,rass35,rass40
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rass import config as C
from rass.config import make_method
from run_experiments import run_job

SUP_SPECS = {
    "none": ("none", {}),
    "brake35": ("brake_only", {"d_safe": 3.5}),
    "brake40": ("brake_only", {"d_safe": 4.0}),
    "rass35": ("rass", {"d_safe": 3.5}),
    "rass40": ("rass", {"d_safe": 4.0}),
    "gate35": ("gate_pass", {"d_safe": 3.5}),
    "gate40": ("gate_pass", {"d_safe": 4.0}),
    "aeb": ("aeb", {}),
}


def build_methods(base, tag, supervisors):
    out = []
    for key in supervisors:
        sup, kw = SUP_SPECS[key]
        name = tag if key == "none" else f"{tag}_{key}"
        out.append(make_method(name, base, sup, **kw))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["idm", "ct", "bc", "ppo"], required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", choices=["val", "test", "extra"], required=True)
    ap.add_argument("--maps", default="")
    ap.add_argument("--supervisors", default="none,brake35,brake40,rass35,rass40")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    seeds = {"val": C.VAL_SEEDS, "test": C.TEST_SEEDS, "extra": C.EXTRA_SEEDS}[args.split]
    split = args.split
    sups = [s.strip() for s in args.supervisors.split(",") if s.strip()]
    methods = build_methods(args.base, args.tag, sups)
    maps = [m.strip() for m in args.maps.split(",") if m.strip()] if args.maps else list(C.MAPS)
    num_scen = {"val": 70, "test": 50, "extra": 100}[split]

    outdir = Path(args.results) / f"{args.tag}_{split}"
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for m in methods:
        for mp in maps:
            for d in C.DENSITIES:
                out = outdir / f"{m['method']}__{mp}__{float(d):g}.csv"
                jobs.append({
                    "stage": f"{args.tag}_{split}", "method": m, "map": mp, "density": float(d),
                    "seeds": list(seeds), "split": split, "out": str(out),
                    "bc_model_path": str(Path(args.model).resolve()) if args.model else "",
                    "num_scenarios": num_scen, "start_seed": 0,
                })
    jobs = [j for j in jobs if not Path(j["out"]).exists()]
    if not jobs:
        print(f"[{args.tag}_{split}] nothing to do", flush=True)
        return
    print(f"[{args.tag}_{split}] {len(jobs)} jobs, workers={args.workers}", flush=True)
    t0 = time.time()
    ok = fail = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.get("ok"):
                ok += 1
                print(f"[{args.tag}_{split}] {i}/{len(jobs)} done {Path(res['out']).name} "
                      f"({res.get('n')} eps, {res.get('sec', 0):.1f}s)", flush=True)
            else:
                fail += 1
                print(f"[{args.tag}_{split}] {i}/{len(jobs)} FAILED {Path(res['out']).name}\n"
                      f"{res.get('error')}", flush=True)
    print(f"[{args.tag}_{split}] finished ok={ok} failed={fail} elapsed={time.time()-t0:.1f}s", flush=True)

    # print a small summary if pandas is available
    try:
        import glob
        import pandas as pd
        fs = sorted(glob.glob(str(outdir / "*.csv")))
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        g = pd.DataFrame()
        g["n"] = df.groupby("method").size()
        g["sum_crash"] = df.groupby(["method", "seed"])["collision"].sum().groupby("method").mean()
        g["comp"] = df.groupby("method")["route_completion"].mean()
        g["oor"] = df.groupby("method")["out_of_road"].mean()
        g = g[["n", "sum_crash", "comp", "oor"]]
        print(g.round(3).to_string())
        (outdir / "summary.csv").write_text(g.round(4).to_string())
    except Exception as exc:  # pragma: no cover
        print("summary skipped:", exc)


if __name__ == "__main__":
    main()
