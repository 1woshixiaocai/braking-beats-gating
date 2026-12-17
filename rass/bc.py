"""Behaviour-cloning base policy: dataset collection, training and inference.

The paper's original policy is a ridge-regression clone of IDM on the standard
259-dimensional MetaDrive observation (240 lidar rays + 19 ego/navigation
features).  For the SMC revision we additionally train a small MLP-BC so that
the learned base policy is a credible (non-degenerate) planner (experiment E4).

Saved artefacts are plain pickle dicts so that any worker can load them without
needing training code.
"""
from __future__ import annotations

import os
import pickle
import numpy as np

from .config import MAPS, DENSITIES, HORIZON_STEPS


class BCModel:
    """Inference wrapper: standardise -> (ridge or MLP) -> clip to [-1, 1]."""

    def __init__(self, kind, mean, std, weights=None, bias=None, model=None, meta=None):
        self.kind = kind
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.weights = weights
        self.bias = bias
        self.model = model
        self.meta = meta or {}

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Z = (X - self.mean) / self.std
        if self.kind == "ridge":
            Y = Z @ self.weights + self.bias
        else:
            Y = self.model.predict(Z)
        return np.clip(Y, -1.0, 1.0).astype(np.float32)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(
            kind=d["kind"],
            mean=d["mean"],
            std=d["std"],
            weights=d.get("weights"),
            bias=d.get("bias"),
            model=d.get("model"),
            meta=d.get("meta"),
        )


def collect_dataset(n_episodes=20, seed_start=100, verbose=True):
    """Collect (observation, IDM action) pairs from the IDM expert.

    Episode i uses map MAPS[i % 3], density DENSITIES[(i // 3) % 3] and
    scenario seed seed_start + i (outside the 0-49 tuning/test seeds).
    """
    from metadrive import MetaDriveEnv
    from metadrive.policy.idm_policy import IDMPolicy
    from .config import CT_THROTTLE  # noqa: F401  (ensures package import works)

    X, Y = [], []
    n_trans = 0
    for i in range(n_episodes):
        map_name = MAPS[i % len(MAPS)]
        density = DENSITIES[(i // len(MAPS)) % len(DENSITIES)]
        seed = seed_start + i
        env = MetaDriveEnv(
            dict(
                map=map_name,
                traffic_density=float(density),
                num_scenarios=1,
                start_seed=seed,
                use_render=False,
                horizon=HORIZON_STEPS,
                agent_policy=IDMPolicy,
                crash_vehicle_done=True,
                crash_object_done=True,
                out_of_road_done=True,
            )
        )
        try:
            obs, info = env.reset(seed=seed)
            steps = 0
            for _ in range(HORIZON_STEPS):
                obs_next, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
                raw = info.get("raw_action")
                if raw is None:
                    raw = env.agent.last_current_action[-1]
                X.append(np.asarray(obs, dtype=np.float32))
                Y.append([float(raw[0]), float(raw[1])])
                steps += 1
                obs = obs_next
                if terminated or truncated:
                    break
            n_trans += steps
            if verbose:
                print(f"[bc-data] ep {i + 1}/{n_episodes} map={map_name} d={density} seed={seed} steps={steps}", flush=True)
        finally:
            env.close()
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if verbose:
        print(f"[bc-data] transitions={len(X)} obs_dim={X.shape[1]} action_dim={Y.shape[1]}", flush=True)
    return X, Y


def _split(X, Y, val_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_frac)))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    return X[tr_idx], Y[tr_idx], X[val_idx], Y[val_idx]


def train_ridge(X, Y, alpha=1e-2, val_frac=0.1, verbose=True):
    Xtr, Ytr, Xva, Yva = _split(X, Y, val_frac)
    mean = Xtr.astype(np.float64).mean(axis=0)
    std = Xtr.astype(np.float64).std(axis=0) + 1e-8
    Ztr = (Xtr - mean) / std
    Zva = (Xva - mean) / std
    d = Ztr.shape[1]
    # ridge with intercept, unpenalised bias
    Xb = np.concatenate([Ztr, np.ones((len(Ztr), 1))], axis=1)
    reg = np.eye(d + 1) * alpha
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Ytr.astype(np.float64))
    weights, bias = W[:d], W[d]
    pred = np.clip(Zva @ weights + bias, -1.0, 1.0)
    mae = np.mean(np.abs(pred - Yva), axis=0)
    if verbose:
        print(f"[ridge] val MAE steer={mae[0]:.4f} throttle={mae[1]:.4f}", flush=True)
    model = BCModel("ridge", mean, std, weights=weights, bias=bias,
                    meta={"alpha": alpha, "n_train": int(len(Xtr)), "val_mae": mae.tolist()})
    return model


def train_mlp(X, Y, hidden=(128, 128), max_iter=400, alpha=1e-4, val_frac=0.1, verbose=True):
    from sklearn.neural_network import MLPRegressor

    Xtr, Ytr, Xva, Yva = _split(X, Y, val_frac)
    mean = Xtr.astype(np.float64).mean(axis=0)
    std = Xtr.astype(np.float64).std(axis=0) + 1e-8
    Ztr = (Xtr - mean) / std
    Zva = (Xva - mean) / std
    model = MLPRegressor(
        hidden_layer_sizes=tuple(hidden),
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=min(256, max(32, len(Ztr) // 10)),
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=0,
        verbose=False,
    )
    model.fit(Ztr, Ytr.astype(np.float64))
    pred = np.clip(model.predict(Zva), -1.0, 1.0)
    mae = np.mean(np.abs(pred - Yva), axis=0)
    if verbose:
        print(f"[mlp] iters={model.n_iter_} val MAE steer={mae[0]:.4f} throttle={mae[1]:.4f}", flush=True)
    wrapped = BCModel("mlp", mean, std, model=model,
                      meta={"hidden": list(hidden), "n_train": int(len(Xtr)), "val_mae": mae.tolist()})
    return wrapped


def train_and_save(X, Y, kind, out_path, hidden=(128, 128), max_iter=400, verbose=True):
    if kind == "ridge":
        model = train_ridge(X, Y, verbose=verbose)
    elif kind == "mlp":
        model = train_mlp(X, Y, hidden=hidden, max_iter=max_iter, verbose=verbose)
    else:
        raise ValueError(kind)
    model.save(out_path)
    if verbose:
        print(f"[bc] saved {kind} model -> {out_path}", flush=True)
    return model
