#!/usr/bin/env python
"""Supplementary experiments for the honest empirical rewrite.

s1: brake-only supervisor on the two weak base policies (CT, MLP-BC) on the
    30 held-out test seeds, d_safe = 3.5 m and 4.0 m.
s2: brake-only margin sweep on IDM (2.0 ... 5.0 m) plus the IDM baseline on the
    20 tuning seeds (0-19), so the sweep is self-contained.

Writes to results/<stage>/<method>__<map>__<density>.csv using the same row
schema as run_experiments.py.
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


def methods_s1():
    out = []
    for base in ("ct", "bc"):
        for d in (3.5, 4.0):
            out.append(make_method(f"{base}_brake_d{int(round(d * 10))}", base, "brake_only", d_safe=d))
    return out


def methods_s2():
    out = [make_method("idm", "idm", "none", d_safe=3.5)]
    for d in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        out.append(make_method(f"idm_brake_d{int(round(d * 10)):02d}", "idm", "brake_only", d_safe=d))
    return out


def methods_s3():
    # brake-only margin sweep on IDM, held-out test seeds (d=3.5 already in e1)
    out = []
    for d in (2.0, 2.5, 3.0, 4.0, 4.5, 5.0):
        out.append(make_method(f"idm_brake_d{int(round(d * 10)):02d}", "idm", "brake_only", d_safe=d))
    return out


STAGES = {
    "s1": (methods_s1, C.TEST_SEEDS, "test"),
    "s2": (methods_s2, C.TUNE_SEEDS, "tune"),
    "s3": (methods_s3, C.TEST_SEEDS, "test"),
}


def build_jobs(stage, results_dir, bc_model):
    fn, seeds, split = STAGES[stage]
    outdir = Path(results_dir) / stage
    jobs = []
    for m in fn():
        for mp in C.MAPS:
            for d in C.DENSITIES:
                out = outdir / f"{m['method']}__{mp}__{float(d):g}.csv"
                jobs.append({
                    "stage": stage, "method": m, "map": mp, "density": float(d),
                    "seeds": list(seeds), "split": split, "out": str(out),
                    "bc_model_path": str(Path(bc_model).resolve()) if bc_model else "",
                })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["s1", "s2", "s3"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--results", default="results")
    ap.add_argument("--bc-model", default="models/bc_mlp.pkl")
    args = ap.parse_args()

    jobs = build_jobs(args.stage, args.results, args.bc_model)
    jobs = [j for j in jobs if not Path(j["out"]).exists()]
    if not jobs:
        print(f"[{args.stage}] nothing to do", flush=True)
        return
    print(f"[{args.stage}] {len(jobs)} jobs, workers={args.workers}", flush=True)
    t0 = time.time()
    ok = fail = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.get("ok"):
                ok += 1
                print(f"[{args.stage}] {i}/{len(jobs)} done {Path(res['out']).name} "
                      f"({res.get('n')} eps, {res.get('sec', 0):.1f}s)", flush=True)
            else:
                fail += 1
                print(f"[{args.stage}] {i}/{len(jobs)} FAILED {Path(res['out']).name}\n{res.get('error')}",
                      flush=True)
    print(f"[{args.stage}] finished ok={ok} failed={fail} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
