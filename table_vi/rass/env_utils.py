"""MetaDrive environment construction and collision diagnostics."""
from __future__ import annotations

import math
import numpy as np

from .config import HORIZON_STEPS


def make_env(map_name, density, policy_cls, num_scenarios=50, start_seed=0):
    """Create a headless single-agent MetaDrive env for one (map, density)."""
    from metadrive import MetaDriveEnv

    cfg = dict(
        map=map_name,
        traffic_density=float(density),
        num_scenarios=int(num_scenarios),
        start_seed=int(start_seed),
        use_render=False,
        horizon=HORIZON_STEPS,
        agent_policy=policy_cls,
        crash_vehicle_done=True,
        crash_object_done=True,
        crash_human_done=True,
        out_of_road_done=True,
    )
    return MetaDriveEnv(cfg)


def _vehicle_objects(ego, env):
    from metadrive.component.vehicle.base_vehicle import BaseVehicle

    objs = env.engine.get_objects()
    out = []
    for oid, obj in objs.items():
        if obj is ego or oid == getattr(ego, "id", None):
            continue
        if isinstance(obj, BaseVehicle):
            out.append(obj)
    return out


def classify_collision(ego, env, theta_front=45.0, theta_rear=135.0):
    """Classify a vehicle collision at the first contact step.

    We use the bearing of the closest other vehicle relative to the ego heading
    at the collision step: |beta| < theta_front -> longitudinal;
    theta_front <= |beta| < theta_rear -> lateral; |beta| >= theta_rear -> rear.
    Returns (collision_type, collision_bearing_deg, distance_to_closest).
    """
    ego_pos = np.asarray(ego.position, dtype=np.float64).reshape(-1)[:2]
    beta_best, d_best = 0.0, float("inf")
    for obj in _vehicle_objects(ego, env):
        p = np.asarray(obj.position, dtype=np.float64).reshape(-1)[:2]
        d = float(np.linalg.norm(p - ego_pos))
        if d < d_best:
            d_best = d
            beta = math.degrees(math.atan2(p[1] - ego_pos[1], p[0] - ego_pos[0]) - float(ego.heading_theta))
            beta_best = (beta + 180.0) % 360.0 - 180.0
    if not np.isfinite(d_best):
        return "other", 0.0, float("nan")
    ab = abs(beta_best)
    if ab < theta_front:
        ctype = "longitudinal"
    elif ab < theta_rear:
        ctype = "lateral"
    else:
        ctype = "rear"
    return ctype, float(beta_best), float(d_best)
