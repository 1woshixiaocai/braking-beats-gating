"""Verify replay keys, re-integrate the trajectory and bootstrap whole seeds."""

from pathlib import Path
import json, math, sys
import pandas as pd, numpy as np

T = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O for verification")
OUT = T / "output"
OUT.mkdir(exist_ok=True)
inputs = Path(sys.argv[1]) if len(sys.argv) > 1 else T / "recover"
print(sys.version, np.__version__, pd.__version__)
x = pd.read_csv(T.parent / "pairs.csv")
assert len(x) == 540 and x.prefix_ok_pair.all() and x.seed.nunique() == 30
orig = x.original_group_F.eq("FL")
rep = x.replay_group_F.eq("FL")
print(pd.crosstab(orig, rep))
for label, s in [
    ("orig", orig),
    ("replay", rep),
    ("common", rep & orig),
    ("onlyorig", orig & ~rep),
    ("onlyreplay", rep & ~orig),
]:
    for name in ["original_vehicle_", "replay_vehicle_"]:
        a = x.loc[s, name + "F"]
        b = x.loc[s, name + "N"]
        print(label, name, len(a), sum(a > b), sum(a < b), sum(a * b), sum((a + b) == 0))
y = x[rep].copy()
y["key"] = y.planner + "_" + y["map"] + "_" + y.density.astype(str) + "_" + y.seed.astype(str)
assert y.key.is_unique
rec = []
for _, r in y.iterrows():
    z = json.loads((inputs / (r.key + ".json")).read_text())
    assert z["ok"] and z["hash"] == r.prefix_hash_F == r.prefix_hash_N and z["key"] == r.key
    assert (
        z["index"] == r.target_index_F == r.target_index_N
        and z["step"] / 10 == r.decision_s_F == r.decision_s_N
    )
    k, dist, now, beta, m, n, g, b, vx, vy, v = z["alert"]
    assert m + n == "FL" and abs(now) < 45 <= abs(beta) < 135 and dist < 3.5
    dt = 0.1
    c = v - vx
    S = z["steer"]
    U = z["tau"]
    # independent integrated trajectory in initial ego frame
    xp = yp = ang = 0.0
    sp = v
    for j in range(k):
        xp += sp * math.cos(ang) * dt
        yp += sp * math.sin(ang) * dt
        ang += sp * S * dt / 4
        sp = np.clip(sp + U * (4 if U >= 0 else 8) * dt, 0, 30)
    dx = g + vx * k * dt - xp
    dy = b + vy * k * dt - yp
    assert (
        abs(math.hypot(dx, dy) - dist) < 1e-5
        and abs((math.degrees(math.atan2(dy, dx)) - z["fixed"] + 180) % 360 - 180) < 1e-4
    )
    assert z["front"] == [S, U] and z["now"] == [S / 2, -1.0]
    assert abs(math.degrees(ang) - z["theta"]) < 1e-5
    assert abs((z["fixed"] - beta - z["theta"] + 180) % 360 - 180) < 1e-5
    fixed = abs(z["fixed"])
    times = np.arange(1, 13) * dt
    X = g - c * times
    Y = b + vy * times
    D = np.hypot(X, Y)
    j = np.argmin(D)
    straight = D[j] < 3.5 and 45 <= abs(math.degrees(math.atan2(Y[j], X[j]))) < 135
    # sufficient conditions on a longitudinal surrogate, not the observed trajectory
    eq3 = (
        c > 0
        and abs(X).min() <= c * 0.05
        and c * 0.05 < abs(b) < g
        and b * b + (c * 0.05) ** 2 < 3.5**2
    )
    eq4 = c > 0 and 0 < X[-1] < abs(b) < g and X[-1] ** 2 + b * b < 3.5**2
    rec.append(
        dict(
            k=k,
            beta0=now,
            beta=beta,
            fixed=z["fixed"],
            turn=z["theta"],
            pos=fixed >= 45,
            lateral=45 <= fixed < 135,
            end=k == 12,
            straight=straight,
            eq3=eq3,
            eq4=eq4,
            ideal=eq3 or eq4,
            tau=U,
            steer=S,
            braking=U < 0,
            full=U <= -0.999999,
            change=abs(S) * 0.5 > 1e-6,
            across=vy,
        )
    )
y = y.join(pd.DataFrame(rec, index=y.index))
assert len(y) == 165
idx = np.random.default_rng(2027).integers(0, 30, (20000, 30))
tab = []


def group(label, mask):
    h = y[mask]
    a = h.F
    b = h.N
    v = (
        h.groupby("seed")
        .agg(n=("F", "size"), f=("F", "sum"), g=("N", "sum"))
        .reindex(range(330, 360), fill_value=0)
        .to_numpy()
    )
    n, f, g = v[idx].sum(axis=1).T
    if not len(h):
        return
    lo, hi = np.percentile(100 * (g[n > 0] - f[n > 0]) / n[n > 0], [2.5, 97.5])
    tab.append(
        dict(
            window=w,
            group=label,
            pairs=len(h),
            seeds=h.seed.nunique(),
            F=a.sum(),
            N=b.sum(),
            Fonly=sum(a > b),
            Nonly=sum(a < b),
            both=sum(a * b),
            neither=sum((a + b) == 0),
            diff_pp=100 * (b - a).mean(),
            low=lo,
            high=hi,
            boot=sum(n > 0),
        )
    )


for w in [1.1, 1.3, 1.2]:
    for q in "FN":
        y[q] = (y["match_" + q].eq("same") & y["delay_s_" + q].le(w)).astype(int)
    group("all", y.k > 0)
    group("common", y.original_group_F.eq("FL"))
    for k in [
        "pos",
        "lateral",
        "end",
        "straight",
        "ideal",
        "eq3",
        "eq4",
        "braking",
        "change",
        "full",
    ]:
        group(k, y[k])
        group("not_" + k, ~y[k])
    for e in [False, True]:
        for u in [False, True]:
            group(f"end{e}_pos{u}", (y.end == e) & (y.pos == u))
    for p in ["bc", "idm"]:
        group(p, y.planner.eq(p))
print(y[["steer", "tau", "across"]].describe())
print(
    "fixed rear",
    sum(y.pos & ~y.lateral),
    "exact longitudinal",
    sum((y.across == 0) & (y.steer == 0) & (y.tau == 0)),
)
a = pd.DataFrame(tab)
print(a[a.window == 1.2].round(2).to_string(index=False))
a.to_csv(OUT / "groups.csv", index=False)
y.to_csv(OUT / "audit165.csv", index=False)

# Composition of the observed paired difference, on the same 30-seed draws
assert y.F.sum() == 45 and y.N.sum() == 4 and (y.F >= y.N).all()
rows = []
for label in ["pos", "end", "straight", "ideal", "change", "braking", "eq3", "eq4"]:
    d = y.F - y.N
    m = (
        pd.DataFrame({"d": d, "part": d * y[label]})
        .groupby(y.seed)
        .sum()
        .reindex(range(330, 360), fill_value=0)
        .to_numpy()
    )
    den, num = m[idx].sum(axis=1).T
    q = np.percentile(100 * num[den > 0] / den[den > 0], [2.5, 97.5])
    rows.append([label, *m.sum(axis=0), 100 * m[:, 1].sum() / m[:, 0].sum(), *q, (den > 0).sum()])
s = pd.DataFrame(rows, columns=["group", "total", "part", "percent", "low", "high", "draws"])
print(s.round(2))
s.to_csv(OUT / "shares.csv", index=False)
for side in "FN":
    assert (y["replay_group_" + side] == "FL").all()
    hits = y[y["crash_vehicle_" + side] == 1]
    assert hits["match_" + side].isin(["same", "different"]).all()
    assert not hits["contact_ids_" + side].str.contains(";").any()
    assert (
        (hits["contact_ids_" + side] == hits["replay_target_" + side])
        == hits["match_" + side].eq("same")
    ).all()
print(a[a.group.isin(["pos", "all", "straight", "ideal"])][["window", "group", "F", "N"]])
print(pd.crosstab(y.pos, y.straight), pd.crosstab(y.pos, y.ideal))
print(
    "median absolute steering correction on discordant pairs",
    (0.5 * y.loc[y.F != y.N, "steer"].abs()).median(),
)


assert y.pos.sum() == 146 and y.straight.sum() == 69 and y.ideal.sum() == 48
assert y.braking.sum() == 6 and y.full.sum() == 0 and y.change.sum() == 152
assert (orig & rep).sum() == 159
assert list(s.part) == [34, 27, 11, 9, 41, 0, 7, 3]
assert (y.loc[y.ideal & (y.F != y.N), "pos"]).all()
for name in ("groups", "shares"):
    pd.testing.assert_frame_equal(
        pd.read_csv(OUT / (name + ".csv")),
        pd.read_csv(T / ("expected_" + name + ".csv")),
        check_exact=False,
        atol=1e-9,
        rtol=1e-10,
    )
print(
    "PASS: 165 prefixes, contact identities, control outputs, 3 windows and all bootstrap summaries"
)
