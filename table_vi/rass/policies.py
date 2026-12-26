"""MetaDrive policy wrappers (imported only inside worker processes).

The engine instantiates ``agent_policy`` with ``(vehicle, seed)``, so the
per-experiment configuration is passed through the module-level ``ACTIVE``
dictionary, which each worker sets before creating/resetting the environment.
"""
from __future__ import annotations

import time
import numpy as np

from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.constants import DEFAULT_AGENT
from metadrive.engine.engine_utils import get_engine
from metadrive.policy.base_policy import BasePolicy
from metadrive.policy.idm_policy import IDMPolicy

from .config import CT_THROTTLE
from .supervisor import SupervisorParams, rass_step

ACTIVE = {"spec": None, "params": SupervisorParams(), "mode": "none", "bc_model": None}
ENV_REF = None
STEP_INFO = {"r": float("inf"), "beta_deg": 0.0, "triggered": False, "branch": "none", "latency_ms": 0.0}


def configure(spec):
    """Set the active method for policies in this worker."""
    ACTIVE["spec"] = spec
    ACTIVE["params"] = SupervisorParams.from_dict(spec["params"])
    ACTIVE["mode"] = spec["sup"]
    # clear any previous-round step info
    STEP_INFO.update({"r": float("inf"), "beta_deg": 0.0, "triggered": False, "branch": "none", "latency_ms": 0.0})


def set_bc_model(model):
    ACTIVE["bc_model"] = model


def set_env_ref(env):
    global ENV_REF
    ENV_REF = env


def get_step_info():
    return STEP_INFO


def _surrounding_agents(ego):
    """Return (positions[n,2], velocities[n,2]) of all other vehicles."""
    objects = get_engine().get_objects()
    pos, vel = [], []
    for oid, obj in objects.items():
        if obj is ego or oid == getattr(ego, "id", None):
            continue
        if isinstance(obj, BaseVehicle):
            p = np.asarray(obj.position, dtype=np.float64).reshape(-1)
            v = np.asarray(obj.velocity, dtype=np.float64).reshape(-1)
            if p.size >= 2 and v.size >= 2:
                pos.append(p[:2])
                vel.append(v[:2])
    if not pos:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pos, dtype=np.float64), np.asarray(vel, dtype=np.float64)


def _apply(ego, base_action):
    params = ACTIVE["params"]
    mode = ACTIVE["mode"]
    apos, avel = _surrounding_agents(ego)
    ego_pos = np.asarray(ego.position, dtype=np.float64).reshape(-1)[:2]
    ego_heading = float(ego.heading_theta)
    ego_speed = float(ego.speed)
    t0 = time.perf_counter()
    out, info = rass_step(ego_pos, ego_heading, ego_speed, apos, avel, base_action, params, mode)
    info["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    STEP_INFO.update(info)
    return out


class IDMResidentPolicy(IDMPolicy):
    """IDM base policy with an optional RASS / brake-only wrapper."""

    def act(self, *args, **kwargs):
        base = super().act(*args, **kwargs)
        return _apply(self.control_object, base)


class ConstThrottleResidentPolicy(BasePolicy):
    """Fixed throttle 0.35, zero steering, with optional supervisor."""

    def __init__(self, control_object, random_seed):
        super().__init__(control_object=control_object, random_seed=random_seed)

    def act(self, *args, **kwargs):
        return _apply(self.control_object, [0.0, CT_THROTTLE])


class BCResidentPolicy(BasePolicy):
    """MLP/ridge behaviour-cloning base policy, with optional supervisor."""

    def __init__(self, control_object, random_seed):
        super().__init__(control_object=control_object, random_seed=random_seed)

    def act(self, *args, **kwargs):
        if ENV_REF is None or ACTIVE["bc_model"] is None:
            raise RuntimeError("BC policy requires ENV_REF and a loaded BC model in ACTIVE['bc_model']")
        obs_obj = ENV_REF.observations[DEFAULT_AGENT] if DEFAULT_AGENT in ENV_REF.observations else next(iter(ENV_REF.observations.values()))
        obs = obs_obj.observe(self.control_object)
        a = ACTIVE["bc_model"].predict(np.asarray(obs)[None, :])[0]
        return _apply(self.control_object, [float(a[0]), float(a[1])])


class PPOResidentPolicy(BasePolicy):
    """Stable-Baselines3 PPO policy (continuous action space), with optional supervisor."""

    def __init__(self, control_object, random_seed):
        super().__init__(control_object=control_object, random_seed=random_seed)

    def act(self, *args, **kwargs):
        if ENV_REF is None or ACTIVE["bc_model"] is None:
            raise RuntimeError("PPO policy requires ENV_REF and a loaded model in ACTIVE['bc_model']")
        obs_obj = ENV_REF.observations[DEFAULT_AGENT] if DEFAULT_AGENT in ENV_REF.observations else next(iter(ENV_REF.observations.values()))
        obs = obs_obj.observe(self.control_object)
        action, _ = ACTIVE["bc_model"].predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        return _apply(self.control_object, [float(a[0]), float(a[1])])


POLICY_CLASSES = {
    "idm": IDMResidentPolicy,
    "ct": ConstThrottleResidentPolicy,
    "bc": BCResidentPolicy,
    "ppo": PPOResidentPolicy,
}
