"""Residual reward adapter over the unchanged benchmark simulation and action path."""
from __future__ import annotations

import numpy as np

from ur7e_bench.env import STREAM_HZ
from ur7e_bench.policy_interface import clip_action
from ur7e_bench.rl_env import URTrackingEnv

from residual_ppo.rewards import residual_tracking_components


class ResidualTrackingEnv(URTrackingEnv):
    """Same base, observations, limiter, failure guards and exact costs for both rewards."""

    def __init__(self, *, residual_base="PID+ModelFF (feasible ref)", residual_params=None,
                 residual_scale=0.05, reward_mode="shaped", interface="v1", **kwargs):
        if not residual_base or interface != "v1":
            raise ValueError("residual PPO requires a base controller and the v1 interface")
        if reward_mode not in ("shaped", "exact", "tracking"):
            raise ValueError("unknown residual reward mode")
        if not np.isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError("residual_scale must be finite and positive")
        self.learning_reward_mode = reward_mode
        super().__init__(residual_base=residual_base, residual_params=residual_params,
                         residual_scale=residual_scale, interface=interface,
                         reward_mode="exact" if reward_mode == "exact" else "shaped", **kwargs)

    def reset(self, **kwargs):
        self.previous_residual = np.zeros(6)
        return super().reset(**kwargs)

    def step(self, action):
        # The shared residual path skips its window on an invalid action. Reset
        # its accumulator here so a failure cannot reuse the preceding penalty.
        self._residual_penalty = 0.0
        obs, reward, terminated, truncated, info = super().step(action)
        if self.learning_reward_mode == "tracking":
            residual = self.residual_scale * clip_action(action)
            components = residual_tracking_components(
                info["cost"], residual, self.previous_residual, info["stream_steps"] / STREAM_HZ,
                violation_count=info["speed_constraint_count"] + info["acceleration_constraint_count"],
                failed=info["failed"],
                remaining_decisions=max(0.0, (self.total_stream_steps - self.stream_steps) / self.every))
            info["reward_components"] = components
            reward = components["total"]
            self.previous_residual = np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, reward, terminated, truncated, info
