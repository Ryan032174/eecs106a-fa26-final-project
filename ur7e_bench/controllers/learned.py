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

    def __init__(self, policy, name: str = "PPO"):
        self.policy = policy
        self.name = name

    def reset(self, ref):
        self.prev_action = np.zeros(6)

    def act(self, obs, ref):
        o = build_obs(obs.q, obs.qd, obs.t, ref, self.prev_action)
        a, _ = self.policy.predict(o, deterministic=True)
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        self.prev_action = a
        _, qd_r, _ = ref.at(obs.t)
        return qd_r + ACTION_SCALE * a