"""Additive reward adapter: identical simulation and exact scoring, new reward only.

Kept separate while older experiments pin rl_env.py and tracking_reward.py.
Reading reward components consumes no observations/noise and advances no physics.
"""
import numpy as np

from .env import STREAM_HZ
from .metrics import W_TAU, W_DTAU, stream_cost
from .rl_env import URTrackingEnv
from .tracking_1mm_bonus import tracking_1mm_components


class URTracking1mmBonusEnv(URTrackingEnv):
    def __init__(self, *args, reward_mode="tracking_1mm_bonus", **kwargs):
        if reward_mode != "tracking_1mm_bonus" or kwargs.get("residual_base") is not None:
            raise ValueError("tracking_1mm_bonus supports pure PPO only")
        # Only this instance adapts the reward. Frozen base implementation stays intact.
        super().__init__(*args, reward_mode="tracking_shared_cost", **kwargs)

    def reset(self, **kwargs):
        # Break the recorder -> bound method -> simulator reference cycle before
        # replacing a plant, so repeated episode resets promptly release memory.
        if hasattr(self, "sim"):
            self.sim.__dict__.pop("sample_cost", None)
        result = super().reset(**kwargs)
        original_cost = self.sim.sample_cost

        def record_cost(ref, tau, previous_tau=None, ori_lever_m=0.):
            cost = original_cost(ref, tau, previous_tau, ori_lever_m)
            index = ref.index(self.sim.data.time)
            geometric = float(stream_cost(self.sim.data.site_xpos[self.sim._tcp], ref.p[index],
                              np.zeros(6), tcp_R=self.sim.data.site_xmat[self.sim._tcp].reshape(3, 3),
                              tcp_R_ref=ref.R, ori_lever_m=ori_lever_m, w_tau=0., w_dtau=0.))
            with np.errstate(over="ignore", invalid="ignore"):
                effort = float(W_TAU * np.sum(tau**2))
                smoothness = float(W_DTAU * np.sum((tau - previous_tau)**2)) if previous_tau is not None else 0.
            self._component_sum += np.array([geometric, effort, smoothness])
            return cost  # Preserve exact stream costs and every existing failure guard.

        self.sim.sample_cost = record_cost
        self._component_sum = np.zeros(3)
        return result

    def step(self, action):
        self._component_sum = np.zeros(3)
        obs, _, terminated, truncated, info = super().step(action)
        count = info["stream_steps"]
        geometric, effort, smoothness = self._component_sum / max(count, 1)
        components = tracking_1mm_components(geometric, effort, smoothness, count / STREAM_HZ,
                        info["speed_constraint_count"] + info["acceleration_constraint_count"], info["failed"])
        info["reward_components"] = components
        info["reward_cost_components"] = dict(geometric=float(geometric), effort=float(effort), smoothness=float(smoothness))
        return obs, components["total"], terminated, truncated, info

    def close(self):
        if hasattr(self, "sim"):
            self.sim.__dict__.pop("sample_cost", None)
        return super().close()
