"""Recover controls up to the first fork using the archived simulator hook."""

from pathlib import Path
import os, sys, json, csv, math, hashlib

if not __debug__ or os.environ.get("PYTHONHASHSEED") != "0":
    raise SystemExit("Set PYTHONHASHSEED=0 and run without -O")
if len(sys.argv) != 3 or not 0 <= int(sys.argv[1]) < int(sys.argv[2]):
    raise SystemExit("Usage: recover.py SHARD_INDEX SHARD_COUNT (zero-based)")
I = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(I))
import full

st, L = full.create_hook()
import bearing

act = st.instrument


class Done(BaseException):
    pass


def recover(pos, head, speed, op, ov, action, params, mode):
    out, info = act(pos, head, speed, op, ov, action, params, mode)
    if L["first"] is not None:
        a = bearing.log[-1]
        delta, tau = bearing.clip_action(action)
        theta = 0.0
        v = max(float(speed), 0.0)
        dt = params.dt
        for k in range(a[0]):
            theta += v / params.wheelbase * delta * dt
            v = min(
                max(v + tau * (params.a_acc if tau >= 0 else params.a_brake) * dt, 0.0),
                params.v_max,
            )
        h = L["digest"].hexdigest()
        z = dict(
            key=key,
            hash=h,
            ok=h == row["prefix_hash"],
            step=L["n"] - 1,
            index=L["target_index"],
            alert=a,
            theta=math.degrees(theta),
            fixed=bearing.wrap_deg(a[3] + math.degrees(theta)),
            steer=delta,
            tau=tau,
            front=list(map(float, out)),
            now=[params.steer_atten * delta, -1.0],
        )
        print(key, z["ok"], flush=True)
        assert z["ok"], key
        assert (
            a[4:6] == ["F", "L"]
            and z["index"] == int(float(row["target_index"]))
            and z["front"] == [delta, tau]
            and z["step"] / 10 == float(row["decision_s"])
        )
        (root / (key + ".json")).write_text(json.dumps(z))
        raise Done
    return out, info


st.instrument = recover
root = I / "heading" / "regenerated"
(root / "raw").mkdir(exist_ok=True, parents=True)
rows = []
for r in csv.DictReader((I / "pairs.csv").open()):
    if r["replay_group_F"] == "FL":
        rows.append({k.removesuffix("_F"): v for k, v in r.items() if not k.endswith("_N")})
assert len(rows) == 165
for row in rows[int(sys.argv[1]) :: int(sys.argv[2])]:
    key = "_".join(row[k] for k in ("planner", "map", "density", "seed"))
    if (root / (key + ".json")).exists():
        continue
    L.clear()
    L.update(digest=hashlib.sha256(), n=0, first=None, contacts=[], errors=[], ego=None)
    try:
        st.worker(
            (
                root,
                (row["planner"], row["map"], float(row["density"]), "front05"),
                [int(row["seed"])],
            )
        )
    except Done:
        pass
