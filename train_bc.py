#!/usr/bin/env python
"""E4 training: collect an IDM-expert dataset and fit a BC policy.

Examples (server):
    python train_bc.py --kind mlp   --out models/bc_mlp.pkl   --episodes 20
    python train_bc.py --kind ridge --out models/bc_ridge.pkl --episodes 20

The dataset is cached in data/bc_dataset.npz and reused for both models.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["mlp", "ridge"], default="mlp")
    ap.add_argument("--out", default="")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--data", default="data/bc_dataset.npz")
    ap.add_argument("--recollect", action="store_true")
    ap.add_argument("--hidden", default="128,128")
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--val-frac", type=float, default=0.1)
    args = ap.parse_args()

    out = args.out or f"models/bc_{args.kind}.pkl"
    data_path = Path(args.data)
    data_path.parent.mkdir(parents=True, exist_ok=True)

    if args.recollect or not data_path.exists():
        from rass.bc import collect_dataset
        print(f"[train_bc] collecting {args.episodes} IDM episodes ...", flush=True)
        X, Y = collect_dataset(n_episodes=args.episodes, seed_start=args.seed_start, verbose=True)
        np.savez_compressed(data_path, X=X, Y=Y)
        print(f"[train_bc] dataset saved to {data_path} shape X={X.shape} Y={Y.shape}", flush=True)
    else:
        d = np.load(data_path)
        X, Y = d["X"], d["Y"]
        print(f"[train_bc] loaded dataset {data_path} X={X.shape} Y={Y.shape}", flush=True)

    if len(X) == 0:
        raise SystemExit("Empty BC dataset")

    from rass.bc import train_and_save
    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip())
    train_and_save(X, Y, args.kind, out, hidden=hidden, max_iter=args.max_iter, verbose=True)


if __name__ == "__main__":
    main()
