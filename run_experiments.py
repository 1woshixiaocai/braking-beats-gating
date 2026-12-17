#!/usr/bin/env python
"""Run E1 / E3 / E4 / E5 experiments and the E6 latency micro-benchmark.

Usage (on the rented server, inside the `rass` conda env):
    python run_experiments.py --stage e1 --workers 8
    python run_experiments.py --stage e4 --workers 8 --bc-model models/bc_mlp.pkl
    python run_experiments.py --stage e3 --workers 8
    python run_experiments.py --stage e5 --workers 4
    python run_experiments.py --stage e6

Every job is one (method, map, density) cell over a list of seeds, written to
`results/<stage>/<method>__<map>__<density>.csv` atomically.  Re-running with
`--skip-existing` (default) resumes after interruptions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FIELDS = [
    "stage", "base_policy", "method", "map", "density", "seed", "split",
    "horizon", "d_safe", "theta_front", "theta_rear", "lat_floor", "rear_floor", "steer_atten",
    "steps", "collision", "crash_vehicle", "crash_object", "out_of_road", "arrive_dest", "max_step",
    "route_completion", "mean_speed", "collision_step", "collision_type", "collision_bearing_deg",
    "nearest_agent_dist", "exposure_time_s", "exposure_steps", "trigger_steps",
    "branch_long_steps", "branch_lat_steps", "branch_rear_steps", "branch_none_steps",
    "latency_ms_mean",
]

_BC_CACHE = {}


def _load_bc(path):
    if path not in _BC_CACHE:
        if str(path).endswith(".zip"):
            from stable_baselines3 import PPO
            _BC_CACHE[path] = PPO.load(path, device="cpu")
        else:
            from rass.bc import BCModel
            _BC_CACHE[path] = BCModel.load(path)
    return _BC_CACHE[path]


def _safe_float(x, default=float("nan")):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def run_episode(env, seed, spec, stage, split):
    """Run one episode with the already-configured policy and return a row dict."""
    import numpy as np
    from rass import config as C
    from rass import policies
    from rass.env_utils import classify_collision

    p = spec["params"]
    obs, info = env.reset(seed=int(seed))
    ego = env.agent

    steps = 0
    speeds = []
    latencies = []
    exposure_steps = 0
    trigger_steps = 0
    branch_counts = {"none": 0, "longitudinal": 0, "lateral": 0, "rear": 0}
    collision = 0
    crash_vehicle = 0
    crash_object = 0
    out_of_road = 0
    arrive_dest = 0
    max_step = 0
    collision_step = -1
    collision_type = "none"
    collision_bearing = float("nan")
    nearest_dist = float("nan")
    route_completion = 0.0

    for _ in range(C.HORIZON_STEPS):
        obs, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        steps += 1

        si = policies.get_step_info()
        if bool(si.get("triggered", False)):
            exposure_steps += 1
            trigger_steps += 1
        br = si.get("branch", "none")
        branch_counts[br] = branch_counts.get(br, 0) + 1
        latencies.append(float(si.get("latency_ms", 0.0)))

        speeds.append(float(info.get("velocity", ego.speed)))
        try:
            route_completion = float(info.get("route_completion", ego.navigation.route_completion))
        except Exception:
            route_completion = float("nan")

        if bool(info.get("crash_vehicle", False)) and not crash_vehicle:
            crash_vehicle = 1
            collision_step = steps
            ctype, cb, nd = classify_collision(ego, env, p["theta_front"], p["theta_rear"])
            collision_type = ctype
            collision_bearing = cb
            nearest_dist = nd
        if bool(info.get("crash", False)):
            collision = 1
        if bool(info.get("crash_object", False)):
            crash_object = 1
        if bool(info.get("out_of_road", False)):
            out_of_road = 1
        if bool(info.get("arrive_dest", False)):
            arrive_dest = 1
        if bool(info.get("max_step", False)):
            max_step = 1

        if bool(terminated) or bool(truncated):
            break

    row = {
        "stage": stage,
        "base_policy": spec["base"],
        "method": spec["method"],
        "map": spec["map"],
        "density": float(spec["density"]),
        "seed": int(seed),
        "split": split,
        "horizon": float(p["horizon"]),
        "d_safe": float(p["d_safe"]),
        "theta_front": float(p["theta_front"]),
        "theta_rear": float(p["theta_rear"]),
        "lat_floor": float(p["lat_floor"]),
        "rear_floor": float(p["rear_floor"]),
        "steer_atten": float(p["steer_atten"]),
        "steps": int(steps),
        "collision": int(collision),
        "crash_vehicle": int(crash_vehicle),
        "crash_object": int(crash_object),
        "out_of_road": int(out_of_road),
        "arrive_dest": int(arrive_dest),
        "max_step": int(max_step),
        "route_completion": _safe_float(route_completion),
        "mean_speed": _safe_float(sum(speeds) / len(speeds) if speeds else 0.0),
        "collision_step": int(collision_step),
        "collision_type": collision_type,
        "collision_bearing_deg": _safe_float(collision_bearing),
        "nearest_agent_dist": _safe_float(nearest_dist),
        "exposure_time_s": exposure_steps * 0.1,
        "exposure_steps": int(exposure_steps),
        "trigger_steps": int(trigger_steps),
        "branch_long_steps": int(branch_counts.get("longitudinal", 0)),
        "branch_lat_steps": int(branch_counts.get("lateral", 0)),
        "branch_rear_steps": int(branch_counts.get("rear", 0)),
        "branch_none_steps": int(branch_counts.get("none", 0)),
        "latency_ms_mean": _safe_float(sum(latencies) / len(latencies) if latencies else 0.0),
    }
    return row


def run_job(job):
    """Worker entry point: one (method, map, density) cell over its seeds."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import numpy as np
    from rass import policies
    from rass.env_utils import make_env

    stage = job["stage"]
    spec = dict(job["method"])
    out_path = Path(job["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".csv.tmp")
    t_job = time.time()
    env = None

    try:
        policies.configure(spec)
        cls = policies.POLICY_CLASSES[spec["base"]]
        if spec["base"] in ("bc", "ppo"):
            policies.set_bc_model(_load_bc(job["bc_model_path"]))
        env = make_env(job["map"], job["density"], cls, num_scenarios=job.get("num_scenarios", 50), start_seed=job.get("start_seed", 0))
        policies.set_env_ref(env)
        rows = []
        for seed in job["seeds"]:
            s = dict(spec)
            s["map"] = job["map"]
            s["density"] = job["density"]
            rows.append(run_episode(env, seed, s, stage, job["split"]))
    except Exception:
        err = traceback.format_exc()
        try:
            out_path.with_suffix(".error.txt").write_text(err, encoding="utf-8")
        except Exception:
            pass
        return {"out": str(out_path), "ok": False, "error": err}
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp_path, out_path)
    return {"out": str(out_path), "ok": True, "n": len(rows), "sec": time.time() - t_job}


def existing_complete(path, seeds):
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            got = {int(r["seed"]) for r in reader}
        return set(map(int, seeds)).issubset(got)
    except Exception:
        return False


def build_jobs(stage, args):
    from rass.config import stage_spec

    methods, maps, densities, seeds, split = stage_spec(stage)
    if args.methods:
        wanted = {m.strip() for m in args.methods.split(",") if m.strip()}
        methods = [m for m in methods if m["method"] in wanted]
    if args.maps:
        want = {m.strip() for m in args.maps.split(",") if m.strip()}
        maps = [m for m in maps if m in want]
    if args.densities:
        want = {float(x) for x in args.densities.split(",") if x.strip()}
        densities = [d for d in densities if float(d) in want]
    if args.limit_seeds:
        seeds = list(seeds)[: int(args.limit_seeds)]

    outdir = Path(args.results) / stage
    jobs = []
    for m in methods:
        for mp in maps:
            for d in densities:
                out = outdir / f"{m['method']}__{mp}__{float(d):g}.csv"
                if args.skip_existing and existing_complete(out, seeds):
                    continue
                job = {
                    "stage": stage, "method": m, "map": mp, "density": float(d),
                    "seeds": list(seeds), "split": split, "out": str(out),
                    "bc_model_path": str(Path(args.bc_model).resolve()) if args.bc_model else "",
                }
                jobs.append(job)
    return jobs


def run_stage(stage, args):
    jobs = build_jobs(stage, args)
    if not jobs:
        print(f"[{stage}] no jobs (all complete or filtered out)", flush=True)
        return
    print(f"[{stage}] {len(jobs)} jobs, workers={args.workers}", flush=True)
    t0 = time.time()
    ok = fail = 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res.get("ok"):
                ok += 1
                print(f"[{stage}] {i}/{len(jobs)} done {Path(res['out']).name} ({res.get('n')} eps, {res.get('sec', 0):.1f}s)", flush=True)
            else:
                fail += 1
                print(f"[{stage}] {i}/{len(jobs)} FAILED {Path(res['out']).name}\n{res.get('error')}", flush=True)
    print(f"[{stage}] finished: ok={ok} failed={fail} elapsed={time.time() - t0:.1f}s", flush=True)
    if fail:
        print(f"[{stage}] some jobs failed; see results/{stage}/*.error.txt", flush=True)


def run_latency_benchmark(out_path, n_calls=20000, n_agents=15, seed=0):
    """E6: micro-benchmark supervisor step cost on CPU (no MetaDrive needed)."""
    import numpy as np
    from rass.supervisor import SupervisorParams, rass_step

    rng = np.random.default_rng(seed)
    p = SupervisorParams()
    ego_pos = np.array([0.0, 0.0])
    heading = 0.0
    speed = 10.0
    apos = rng.uniform([-20, -15], [40, 15], size=(n_agents, 2))
    avel = rng.uniform([-5, -5], [15, 5], size=(n_agents, 2))
    apos = apos[np.linalg.norm(apos, axis=1) > 2.0]

    for _ in range(1000):
        rass_step(ego_pos, heading, speed, apos, avel, [0.1, 0.5], p, mode="rass")

    ts = np.empty(n_calls, dtype=np.float64)
    for i in range(n_calls):
        t0 = time.perf_counter()
        rass_step(ego_pos, heading, speed, apos, avel, [0.1, 0.5], p, mode="rass")
        ts[i] = (time.perf_counter() - t0) * 1000.0
    out = {
        "n_calls": int(n_calls),
        "n_agents": int(len(apos)),
        "mean_ms": float(ts.mean()),
        "median_ms": float(np.median(ts)),
        "p95_ms": float(np.percentile(ts, 95)),
        "p99_ms": float(np.percentile(ts, 99)),
        "max_ms": float(ts.max()),
        "python": sys.version,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[e6] latency:", json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["e1", "e3", "e4", "e5", "e6", "all"])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--results", default="results")
    ap.add_argument("--bc-model", default="models/bc_mlp.pkl")
    ap.add_argument("--methods", default="", help="comma separated method names (filter)")
    ap.add_argument("--maps", default="", help="comma separated maps, e.g. SSS,X,C")
    ap.add_argument("--densities", default="", help="comma separated densities, e.g. 0.1,0.3")
    ap.add_argument("--limit-seeds", type=int, default=0, help="use only first N seeds (smoke test)")
    ap.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = ap.parse_args()

    if args.stage == "e6":
        run_latency_benchmark(Path(args.results) / "latency.json")
        return
    if args.stage == "all":
        for st in ("e1", "e4", "e3", "e5"):
            run_stage(st, args)
        run_latency_benchmark(Path(args.results) / "latency.json")
        return
    run_stage(args.stage, args)


if __name__ == "__main__":
    main()
