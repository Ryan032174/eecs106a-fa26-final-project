"""Adapter that runs a trained RL policy through the shared UREnv.run harness,
so it is evaluated with exactly the same plant, references and metrics as the
classical controllers."""
from __future__ import annotations

import numpy as np

from ..rl_env import ACTION_SCALE, CONTROL_HZ, build_obs
from .base import Controller


class PolicyController(Controller):
    """Wraps any policy with predict(obs, deterministic=True) -> (action, state),
    e.g. a Stable-Baselines3 model. Output: qd_ref + ACTION_SCALE * action."""

    output = "velocity"
    rate_hz = CONTROL_HZ

    def __init__(self, policy, name: str = "PPO", obs_mean=None, obs_var=None,
                 clip_obs: float = 10.0, eps: float = 1e-8):
        """obs_mean/obs_var: the training-time observation normalization
        (VecNormalize.obs_rms); without them a policy trained on normalized
        observations sees garbage."""
        self.policy = policy
        self.name = name
        self.obs_mean = None if obs_mean is None else np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = None if obs_var is None else np.sqrt(np.asarray(obs_var, dtype=np.float32) + eps)
        self.clip_obs = clip_obs

    def reset(self, ref):
        self.prev_action = np.zeros(6)

    def act(self, obs, ref):
        o = build_obs(obs.q, obs.qd, obs.t, ref, self.prev_action)
        if self.obs_mean is not None:
            o = np.clip((o - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs).astype(np.float32)
        a, _ = self.policy.predict(o, deterministic=True)
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        self.prev_action = a
        _, qd_r, _ = ref.at(obs.t)
        return qd_r + ACTION_SCALE * a


def load_ppo(seed: int = 0, results_dir=None, name: str = "PPO") -> PolicyController:
    """Load results/ppo_seed{seed}.zip and its VecNormalize statistics as a controller
    (needs stable-baselines3)."""
    import pathlib
    import pickle

    from stable_baselines3 import PPO

    d = pathlib.Path(results_dir) if results_dir else pathlib.Path(__file__).resolve().parents[2] / "results"
    model = PPO.load(d / f"ppo_seed{seed}.zip", device="cpu")
    with open(d / f"ppo_seed{seed}_vecnorm.pkl", "rb") as f:
        vn = pickle.load(f)
    return PolicyController(model, name=name, obs_mean=vn.obs_rms.mean, obs_var=vn.obs_rms.var,
                            clip_obs=vn.clip_obs)