"""Experiment matrix and default parameters for the RASS SMC 2027 revision.

All methods are described by plain dicts so that the same specification can be
sent to worker processes, written into each CSV row, and read back by the
analysis scripts.
"""
from __future__ import annotations

MAPS = ["SSS", "X", "C"]
DENSITIES = [0.1, 0.3, 0.5]
TEST_SEEDS = list(range(20, 50))   # 30 held-out test seeds (seeds 20-49)
TUNE_SEEDS = list(range(0, 20))    # 20 tuning / ablation seeds (seeds 0-19)
VAL_SEEDS = list(range(50, 70))    # 20 validation seeds for learned-planner model selection
EXTRA_SEEDS = list(range(70, 100))  # 30 fresh held-out seeds for replication
HORIZON_STEPS = 600                # 600 decision steps x 0.1 s = 60 s per episode
DECISION_DT = 0.1

# Defaults of the supervisor (Section IV of the paper)
DEFAULT_PARAMS = dict(
    horizon=1.2,        # rollout horizon H (s)
    dt=0.1,             # rollout step (s)
    wheelbase=4.0,      # L (m)
    a_acc=4.0,          # a^+_max (m/s^2)
    a_brake=8.0,        # a^-_max (m/s^2)
    v_max=30.0,         # rollout speed cap (m/s)
    d_safe=3.5,         # safety margin d_safe (m)
    theta_front=45.0,   # longitudinal sector boundary (deg)
    theta_rear=135.0,   # rear sector boundary (deg)
    lat_floor=0.25,     # lateral throttle floor
    rear_floor=0.40,    # rear throttle floor
    steer_atten=0.5,    # steering attenuation in the brake branch
    aeb_ttc=1.5,        # AEB-style baseline: time-to-collision threshold (s)
)

CT_THROTTLE = 0.35      # constant-throttle base policy


def make_method(name, base, sup, **param_overrides):
    """Create a method specification.

    base: "idm" | "ct" | "bc"
    sup : "none" | "brake_only" | "rass"
    """
    params = dict(DEFAULT_PARAMS)
    params.update(param_overrides)
    return {
        "method": name,
        "base": base,
        "sup": sup,
        "params": params,
    }


def _margin_methods():
    out = []
    # Main paper table uses 3.0/3.5/4.0; the sweep adds 2.0/2.5/4.5/5.0.
    for d in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        out.append(make_method(f"idm_rass_d{int(round(d * 10)):02d}", "idm", "rass", d_safe=d))
    return out


# ---------------------------------------------------------------------------
# E1: main comparison on held-out test seeds 20-49 (Table I, II, III, IV, V)
# ---------------------------------------------------------------------------
METHODS_E1 = [
    make_method("idm", "idm", "none", d_safe=3.5),
    make_method("idm_brake_d35", "idm", "brake_only", d_safe=3.5),
    *_margin_methods(),
    # Constant-throttle base policy (Table VII block 2)
    make_method("ct", "ct", "none", d_safe=3.5),
    make_method("ct_rass_d35", "ct", "rass", d_safe=3.5),
    make_method("ct_rass_d40", "ct", "rass", d_safe=4.0),
]


# ---------------------------------------------------------------------------
# E3: ablations on tuning seeds 0-19 (Table V + sensitivity analysis)
# ---------------------------------------------------------------------------
def make_e3_methods():
    out = []
    # Rollout horizon sweep at d_safe=3.5
    for h in (0.6, 0.9, 1.2, 1.5, 1.8):
        out.append(make_method(f"idm_rass_h{int(round(h * 10)):02d}", "idm", "rass", horizon=h, d_safe=3.5))
    # Sector-bound grid
    for tf in (30.0, 45.0, 60.0):
        for tr in (120.0, 135.0, 150.0):
            if abs(tf - 45.0) < 1e-9 and abs(tr - 135.0) < 1e-9:
                # default already evaluated in E1; still run on tuning seeds so
                # the sector table is complete and self-contained.
                pass
            out.append(
                make_method(
                    f"idm_rass_sec{int(tf)}_{int(tr)}",
                    "idm",
                    "rass",
                    theta_front=tf,
                    theta_rear=tr,
                    d_safe=3.5,
                )
            )
    # Throttle-floor one-at-a-time sweeps (default lat=0.25, rear=0.40)
    for lf in (0.0, 0.15, 0.25, 0.40):
        out.append(
            make_method(f"idm_rass_lat{int(round(lf * 100)):02d}_rear40", "idm", "rass",
                        lat_floor=lf, rear_floor=0.40, d_safe=3.5)
        )
    for rf in (0.25, 0.40, 0.55):
        if abs(rf - 0.40) < 1e-9:
            continue  # default already covered above
        out.append(
            make_method(f"idm_rass_lat25_rear{int(round(rf * 100)):02d}", "idm", "rass",
                        lat_floor=0.25, rear_floor=rf, d_safe=3.5)
        )
    # Steering attenuation in the braking branch (default 0.5)
    out.append(make_method("idm_rass_atten10", "idm", "rass", steer_atten=1.0, d_safe=3.5))
    return out


METHODS_E3 = make_e3_methods()


# ---------------------------------------------------------------------------
# E4: behaviour-cloned base policy (MLP) on held-out test seeds 20-49
# ---------------------------------------------------------------------------
METHODS_E4 = [
    make_method("bc", "bc", "none", d_safe=3.5),
    make_method("bc_rass_d35", "bc", "rass", d_safe=3.5),
    make_method("bc_rass_d40", "bc", "rass", d_safe=4.0),
]


# ---------------------------------------------------------------------------
# E5: dense-traffic rear-branch stress test (map SSS/X/C, density 0.7)
# ---------------------------------------------------------------------------
E5_DENSITY = 0.7
METHODS_E5 = [
    make_method("ct", "ct", "none", d_safe=3.5),
    make_method("ct_rass_d35", "ct", "rass", d_safe=3.5),
    make_method("idm_rass_d35", "idm", "rass", d_safe=3.5),
]


def stage_spec(stage):
    """Return (methods, maps, densities, seeds, split) for a stage."""
    if stage == "e1":
        return METHODS_E1, MAPS, DENSITIES, TEST_SEEDS, "test"
    if stage == "e3":
        return METHODS_E3, MAPS, DENSITIES, TUNE_SEEDS, "tune"
    if stage == "e4":
        return METHODS_E4, MAPS, DENSITIES, TEST_SEEDS, "test"
    if stage == "e5":
        return METHODS_E5, MAPS, [E5_DENSITY], TUNE_SEEDS, "tune"
    raise ValueError(f"Unknown stage: {stage}")


if __name__ == "__main__":
    print("E1 methods:", len(METHODS_E1))
    print("E3 methods:", len(METHODS_E3))
    print("E4 methods:", len(METHODS_E4))
    print("E5 methods:", len(METHODS_E5))
