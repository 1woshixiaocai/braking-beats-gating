#!/usr/bin/env python
"""Summaries and paired bootstrap CIs for round-3 experiments:
   AEB baseline, fresh seeds 70-99, unseen maps SOS/SUS."""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "x" / "results"
B = 10000
RNG = np.random.default_rng(2026)

def load(name):
    fs = sorted(glob.glob(str(ROOT / name / "*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None

def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = d[RNG.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(1, max(p, 2 / (B + 1))))

def per_seed(df):
    return df.groupby(["method", "seed"]).agg(
        sum_crash=("collision", "sum"), comp=("route_completion", "mean"),
        perep=("collision", "mean"), oor=("out_of_road", "mean"), arr=("arrive_dest", "mean")
    ).reset_index()

def summary(ps):
    rows = {}
    for m, s in ps.groupby("method"):
        row = {"n": int(len(s))}
        for k in ["sum_crash", "perep", "comp", "oor", "arr"]:
            row[k] = float(s[k].mean())
        rows[m] = row
    return rows

def main():
    out = {}
    # AEB: one dir per planner, compare to base methods in main test data
    base_df = pd.concat([load(n) for n in ["e1", "e4", "s1", "s3", "bclarge_test"]], ignore_index=True)
    ps_base = per_seed(base_df)
    aeb_map = {"aebidm_test": "idm", "aebct_test": "ct", "aebbc20_test": "bc", "aebbclarge_test": "bclarge"}
    out["aeb"] = {}
    for d, base in aeb_map.items():
        df = load(d)
        if df is None:
            continue
        ps = per_seed(df)
        m = ps.method.iloc[0]
        s = ps.set_index("seed")
        b = ps_base[ps_base.method == base].set_index("seed")
        common = s.index.intersection(b.index)
        if len(common) == 0:
            continue
        out["aeb"][base] = {
            "method": m, "aeb": s.loc[common].mean().to_dict(),
            "base": b.loc[common].mean().to_dict(),
            "d_crash": paired(s.loc[common].sum_crash, b.loc[common].sum_crash),
            "d_comp": paired(s.loc[common].comp, b.loc[common].comp),
        }
    # extra seeds: each dir is a planner tag; base method name = tag
    out["extra"] = {}
    for tag, base in [("idmx", "idmx"), ("ctx", "ctx"), ("bc20x", "bc20x"), ("bclargex", "bclargex")]:
        df = load(f"{tag}_extra")
        if df is None:
            continue
        ps = per_seed(df)
        out["extra"][tag] = summary(ps)
        s = ps.set_index("seed")
        if base in s.index:
            for m in sorted(ps.method.unique()):
                if m == base:
                    continue
                if m in s.index and (s.index == s.index).all():
                    pass
        # paired contrasts vs base and brake-vs-rass
        piv = ps.pivot(index="seed", columns="method", values=["sum_crash", "comp"])
        cts = {}
        for m in sorted(ps.method.unique()):
            if m == base:
                continue
            cts[f"{m}_vs_{base}"] = {
                "crash": paired(piv.loc[:, ("sum_crash", m)], piv.loc[:, ("sum_crash", base)]),
                "comp": paired(piv.loc[:, ("comp", m)], piv.loc[:, ("comp", base)]),
            }
        for mm in ["brake35", "brake40"]:
            for rr in ["rass35", "rass40"]:
                mb, mr = f"{tag}_{mm}", f"{tag}_{rr}"
                if mb in piv.columns.get_level_values(1) and mr in piv.columns.get_level_values(1):
                    cts[f"{mb}_vs_{mr}"] = {
                        "crash": paired(piv.loc[:, ("sum_crash", mb)], piv.loc[:, ("sum_crash", mr)]),
                        "comp": paired(piv.loc[:, ("comp", mb)], piv.loc[:, ("comp", mr)]),
                    }
        out["extra"][tag]["contrasts"] = cts
    # new maps
    out["newmaps"] = {}
    for tag in ["idmnew", "bclargew"]:
        df = load(f"{tag}_test")
        if df is None:
            continue
        ps = per_seed(df)
        out["newmaps"][tag] = summary(ps)
        piv = ps.pivot(index="seed", columns="method", values=["sum_crash", "comp"])
        base = tag
        cts = {}
        for m in sorted(ps.method.unique()):
            if m == base:
                continue
            cts[f"{m}_vs_{base}"] = {
                "crash": paired(piv.loc[:, ("sum_crash", m)], piv.loc[:, ("sum_crash", base)]),
                "comp": paired(piv.loc[:, ("comp", m)], piv.loc[:, ("comp", base)]),
            }
        for mm, rr in [("brake35", "rass35"), ("brake40", "rass40")]:
            mb, mr = f"{tag}_{mm}", f"{tag}_{rr}"
            if mb in piv.columns.get_level_values(1) and mr in piv.columns.get_level_values(1):
                cts[f"{mb}_vs_{mr}"] = {
                    "crash": paired(piv.loc[:, ("sum_crash", mb)], piv.loc[:, ("sum_crash", mr)]),
                }
        out["newmaps"][tag]["contrasts"] = cts

    (HERE / "round3_numbers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    # print readable
    for sec in ["aeb", "newmaps"]:
        print("=====", sec)
        for k, v in out.get(sec, {}).items():
            if sec == "aeb":
                print(k, {kk: round(vv, 3) for kk, vv in v["aeb"].items() if kk != "method"},
                      "base:", {kk: round(vv, 3) for kk, vv in v["base"].items()})
                print("  dcrash", [round(x, 3) for x in v["d_crash"]], "dcomp", [round(x, 3) for x in v["d_comp"]])
            else:
                print(k, {m: {kk: round(vv, 3) for kk, vv in row.items() if kk != "n"} for m, row in v.items() if m != "contrasts"})
                for ck, cv in v["contrasts"].items():
                    print("  ", ck, {kk: [round(x, 3) for x in vv] for kk, vv in cv.items()})
    print("===== extra")
    for tag, v in out.get("extra", {}).items():
        print(tag, {m: {kk: round(vv, 3) for kk, vv in row.items() if kk != "n"} for m, row in v.items() if m != "contrasts"})
        for ck, cv in v["contrasts"].items():
            print("  ", ck, {kk: [round(x, 3) for x in vv] for kk, vv in cv.items()})

if __name__ == "__main__":
    main()
