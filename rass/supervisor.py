"""Pure-NumPy implementation of the RASS supervisor and its brake-only variant.

This module deliberately has no dependency on MetaDrive so that it can be
unit-tested on any machine (and timed on CPU for E6).

Conventions
-----------
* Positions are 2-D arrays (x, y) in metres.
* Headings are radians, measured counter-clockwise from +x, as returned by
  MetaDrive's ``vehicle.heading_theta``.
* Actions are ``(delta, tau)`` in [-1, 1]: steering and throttle/brake.
* Bearing ``beta`` is the angle of the vector from the predicted ego position
  to the predicted conflict point, measured relative to the predicted ego
  heading at the closest point of the rollout, wrapped to [-180, 180] degrees.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass
class SupervisorParams:
    horizon: float = 1.2
    dt: float = 0.1
    wheelbase: float = 4.0
    a_acc: float = 4.0
    a_brake: float = 8.0
    v_max: float = 30.0
    d_safe: float = 3.5
    theta_front: float = 45.0
    theta_rear: float = 135.0
    lat_floor: float = 0.25
    rear_floor: float = 0.40
    steer_atten: float = 0.5
    aeb_ttc: float = 1.5

    @classmethod
    def from_dict(cls, d):
        names = {f for f in cls.__dataclass_fields__}
        return cls(**{k: float(v) for k, v in d.items() if k in names})

    def to_dict(self):
        return asdict(self)


def clip_action(action):
    a = np.asarray(action, dtype=np.float64).reshape(2)
    return [float(np.clip(a[0], -1.0, 1.0)), float(np.clip(a[1], -1.0, 1.0))]


def wrap_deg(angle_deg):
    """Wrap angle in degrees to [-180, 180)."""
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def rollout_risk(ego_pos, ego_heading, ego_speed, agent_pos, agent_vel, delta, throttle, params):
    """Roll out the kinematic bicycle model for one candidate action.

    Returns (r, beta_deg, agent_idx, k_star), where ``r`` is the minimum
    predicted centre-to-centre distance to any surrounding agent over the
    horizon, ``beta_deg`` is the conflict bearing at the closest approach and
    ``agent_idx`` is the index of the closest agent (-1 if no agents / no
    horizon).  If there are no agents, r = inf.
    """
    K = max(1, int(round(params.horizon / params.dt)))
    apos = np.asarray(agent_pos, dtype=np.float64)
    if apos.size == 0:
        return float("inf"), 0.0, -1, 0
    apos = apos.reshape(-1, 2)
    avel = np.asarray(agent_vel, dtype=np.float64).reshape(-1, 2)

    x, y = float(ego_pos[0]), float(ego_pos[1])
    theta = float(ego_heading)
    v = float(max(ego_speed, 0.0))

    best_r = float("inf")
    best_beta = 0.0
    best_idx = -1
    best_k = 0

    for k in range(1, K + 1):
        t = k * params.dt
        a = throttle * params.a_acc if throttle >= 0.0 else throttle * params.a_brake
        v_next = float(np.clip(v + a * params.dt, 0.0, params.v_max))
        theta_next = theta + (v / params.wheelbase) * delta * params.dt
        x_next = x + v * math.cos(theta) * params.dt
        y_next = y + v * math.sin(theta) * params.dt

        pred = apos + avel * t
        dx = pred[:, 0] - x_next
        dy = pred[:, 1] - y_next
        d = np.sqrt(dx * dx + dy * dy)
        idx = int(np.argmin(d))
        if float(d[idx]) < best_r:
            best_r = float(d[idx])
            best_beta = wrap_deg(math.degrees(math.atan2(dy[idx], dx[idx]) - theta_next))
            best_idx = idx
            best_k = k

        x, y, theta, v = x_next, y_next, theta_next, v_next

    return best_r, best_beta, best_idx, best_k


def aeb_min_ttc(ego_pos, ego_heading, ego_speed, agent_pos, agent_vel, corridor=2.0):
    """Minimum time-to-collision (s) to vehicles ahead inside a corridor."""
    apos = np.asarray(agent_pos, dtype=np.float64)
    if apos.size == 0:
        return float("inf")
    apos = apos.reshape(-1, 2)
    avel = np.asarray(agent_vel, dtype=np.float64).reshape(-1, 2)
    dx = apos[:, 0] - ego_pos[0]
    dy = apos[:, 1] - ego_pos[1]
    hx, hy = math.cos(ego_heading), math.sin(ego_heading)
    fwd = dx * hx + dy * hy
    lat = -dx * hy + dy * hx
    vf = avel[:, 0] * hx + avel[:, 1] * hy
    closing = ego_speed - vf
    mask = (fwd > 0.0) & (np.abs(lat) < corridor) & (closing > 0.1)
    if not mask.any():
        return float("inf")
    return float(np.min(fwd[mask] / closing[mask]))


def rass_step(ego_pos, ego_heading, ego_speed, agent_pos, agent_vel, base_action, params: SupervisorParams, mode="rass"):
    """Apply one supervisor step.

    mode:
      * "none"       : monitor only; base action returned unchanged
      * "brake_only" : brake (with steering attenuation) whenever r < d_safe
      * "rass"       : conflict-type-aware gating (Algorithm 1)
      * "gate_pass"  : gating without throttle floors; brakes for longitudinal
                       conflicts and leaves lateral/rear actions untouched
      * "aeb"        : time-to-collision baseline inside a forward corridor

    Returns
    -------
    out_action : [delta, tau]
    info : dict with keys ``r``, ``beta_deg``, ``triggered``, ``branch``
           (branch is one of "none", "longitudinal", "lateral", "rear";
           for mode="none" it is always "none" even if ``triggered`` is True,
           because no intervention is applied).
    """
    delta, tau = clip_action(base_action)
    r, beta, _, _ = rollout_risk(
        ego_pos, ego_heading, ego_speed, agent_pos, agent_vel, delta, tau, params
    )
    triggered = bool(r < params.d_safe)
    info = {"r": r, "beta_deg": beta, "triggered": triggered, "branch": "none"}

    if mode == "aeb":
        ttc = aeb_min_ttc(ego_pos, ego_heading, ego_speed, agent_pos, agent_vel)
        info["ttc"] = ttc
        if ttc < params.aeb_ttc:
            info["triggered"] = True
            info["branch"] = "aeb"
            return [params.steer_atten * delta, -1.0], info
        info["triggered"] = False
        return [delta, tau], info

    if mode == "none" or not triggered:
        return [delta, tau], info

    if mode == "brake_only":
        out = [params.steer_atten * delta, -1.0]
        info["branch"] = "longitudinal"
        return out, info

    if mode == "gate_pass":
        ab = abs(beta)
        if ab < params.theta_front:
            info["branch"] = "longitudinal"
            return [params.steer_atten * delta, -1.0], info
        info["branch"] = "lateral" if ab < params.theta_rear else "rear"
        return [delta, tau], info

    if mode != "rass":
        raise ValueError(f"Unknown supervisor mode: {mode}")

    ab = abs(beta)
    if ab < params.theta_front:
        out = [params.steer_atten * delta, -1.0]
        info["branch"] = "longitudinal"
    elif ab < params.theta_rear:
        out = [delta, max(tau, params.lat_floor)]
        info["branch"] = "lateral"
    else:
        out = [delta, max(tau, params.rear_floor)]
        info["branch"] = "rear"
    return out, info
