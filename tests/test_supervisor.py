"""Pure-NumPy unit tests for rass.supervisor (no MetaDrive needed).

Run from the rass_experiments directory:
    python tests/test_supervisor.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rass.supervisor import SupervisorParams, rass_step, rollout_risk, wrap_deg  # noqa: E402


def test_wrap():
    assert abs(wrap_deg(181) + 179) < 1e-9
    assert abs(wrap_deg(-181) - 179) < 1e-9
    assert abs(wrap_deg(180) + 180) < 1e-9
    assert abs(wrap_deg(0)) < 1e-9


def test_no_agents():
    p = SupervisorParams()
    out, info = rass_step([0, 0], 0.0, 5.0, np.zeros((0, 2)), np.zeros((0, 2)), [0.2, 0.5], p, "rass")
    assert out == [0.2, 0.5]
    assert not info["triggered"]
    assert info["r"] == float("inf")
    assert info["branch"] == "none"


def test_longitudinal_brake():
    p = SupervisorParams(d_safe=3.5)
    # static obstacle straight ahead -> longitudinal sector -> brake with 0.5*delta
    out, info = rass_step([0, 0], 0.0, 5.0, [[3.0, 0.0]], [[0.0, 0.0]], [0.2, 0.6], p, "rass")
    assert info["triggered"]
    assert info["branch"] == "longitudinal", info
    assert abs(out[0] - 0.1) < 1e-9 and abs(out[1] + 1.0) < 1e-9


def test_lateral_pass():
    p = SupervisorParams(d_safe=3.5)
    # adjacent vehicle abeam at 2.5 m lateral offset with the same speed -> lateral sector
    out, info = rass_step([0, 0], 0.0, 10.0, [[0.0, 2.5]], [[10.0, 0.0]], [0.0, 0.1], p, "rass")
    assert info["triggered"], info
    assert info["branch"] == "lateral", info
    assert abs(out[0] - 0.0) < 1e-9
    assert abs(out[1] - 0.25) < 1e-9  # max(tau, lat_floor)


def test_rear_accelerate():
    p = SupervisorParams(d_safe=3.5)
    # follower tailgates at 2 m with same speed -> rear sector -> throttle >= 0.40
    out, info = rass_step([0, 0], 0.0, 10.0, [[-2.0, 0.0]], [[10.0, 0.0]], [0.3, 0.0], p, "rass")
    assert info["triggered"], info
    assert info["branch"] == "rear", info
    assert abs(out[0] - 0.3) < 1e-9
    assert abs(out[1] - 0.40) < 1e-9


def test_lateral_floor_does_not_slow_planner():
    p = SupervisorParams(d_safe=3.5)
    out, info = rass_step([0, 0], 0.0, 10.0, [[0.0, 2.5]], [[10.0, 0.0]], [0.0, 0.3], p, "rass")
    assert info["branch"] == "lateral", info
    assert abs(out[1] - 0.3) < 1e-9  # max(tau, floor) preserves larger throttle


def test_brake_only_always_brakes():
    p = SupervisorParams(d_safe=3.5)
    # lateral scenario: brake_only ignores bearing and applies the brake branch
    out, info = rass_step([0, 0], 0.0, 10.0, [[0.0, 2.5]], [[10.0, 0.0]], [0.2, 0.1], p, "brake_only")
    assert info["triggered"]
    assert abs(out[0] - 0.1) < 1e-9 and abs(out[1] + 1.0) < 1e-9


def test_margin_monotonicity():
    # fixed scenario: r is between 1.5 and 4 m -> larger d_safe triggers, smaller doesn't
    apos, avel = [[9.5, 0.0]], [[0.0, 0.0]]
    r, *_ = rollout_risk([0, 0], 0.0, 5.0, apos, avel, 0.0, 0.5, SupervisorParams())
    assert 1.0 < r < 4.5, r
    lo = r * 0.5
    hi = min(r * 1.2, r + 1.0)
    _, info_lo = rass_step([0, 0], 0.0, 5.0, apos, avel, [0, 0.5], SupervisorParams(d_safe=lo), "rass")
    _, info_hi = rass_step([0, 0], 0.0, 5.0, apos, avel, [0, 0.5], SupervisorParams(d_safe=hi), "rass")
    assert (not info_lo["triggered"]) and info_hi["triggered"]


def test_no_intervention_mode_still_monitors():
    p = SupervisorParams(d_safe=3.5)
    out, info = rass_step([0, 0], 0.0, 5.0, [[3.0, 0.0]], [[0.0, 0.0]], [0.2, 0.6], p, "none")
    assert out == [0.2, 0.6]
    assert info["triggered"] and info["branch"] == "none"


def test_gate_pass_returns_planner_action_on_lateral():
    p = SupervisorParams(d_safe=3.5)
    # pass-through gate: lateral conflict returns the planner action verbatim,
    # including a throttle below RASS's 0.25 floor
    out, info = rass_step([0, 0], 0.0, 10.0, [[0.0, 2.5]], [[10.0, 0.0]], [0.0, 0.1], p, "gate_pass")
    assert info["triggered"], info
    assert info["branch"] == "lateral", info
    assert abs(out[0] - 0.0) < 1e-9 and abs(out[1] - 0.1) < 1e-9
    # longitudinal conflict still brakes
    out2, info2 = rass_step([0, 0], 0.0, 5.0, [[3.0, 0.0]], [[0.0, 0.0]], [0.2, 0.6], p, "gate_pass")
    assert info2["branch"] == "longitudinal", info2
    assert abs(out2[0] - 0.1) < 1e-9 and abs(out2[1] + 1.0) < 1e-9


def test_bearing_range():
    p = SupervisorParams()
    rng = np.random.default_rng(0)
    for _ in range(20):
        apos = rng.uniform(-10, 10, size=(5, 2))
        avel = rng.uniform(-5, 5, size=(5, 2))
        r, beta, idx, k = rollout_risk([0, 0], rng.uniform(-3, 3), 8.0, apos, avel, 0.1, 0.4, p)
        assert np.isfinite(r) and -180.0 <= beta <= 180.0 and 0 <= idx < 5 and 1 <= k <= 12


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"All {len(fns)} tests passed.")
