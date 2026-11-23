"""Gymnasium wrapper around the shared UREnv for RL training.

Fairness rules this wrapper enforces (same as the classical baselines):
* Same plant, same command channel: velocity mode (UR speedj on PolyScope 5.22).
* Same feedforward: the action is a correction around qd_ref,
  qd_cmd = qd_ref + ACTION_SCALE * a, a in [-1, 1]^6, exactly the structure of
  VelocityPIDFeedforward (qd_ref + feedback).
* Same information: tracking error, joint state, and the shared reference
  preview (PREVIEW_H points, one control period apart). Plant parameters are
  never observed by the policy (`info["plant"]` is for logging/critics only).
* Same objective: reward = -(shared per-step cost), see metrics.episode_cost.
  Episodes have fixed length unless the state becomes unsafe. Because every
  reward is negative, ending early must never pay: an unsafe step is charged the
  worst per-step reward for EVERY step left in the episode (and per-step rewards
  are clipped at that worst value), so dying is always worse than continuing.

Training distribution (domain randomization): defined once in
ur7e_bench/randomization.py and shared with the classical tuner. The +2 kg
payload test is deliberately OUTSIDE that range.
"""
from __future__ import annotations

import functools

import gymnasium as gym
import numpy as np

from .env import MEASURED_JOINT_NOISE_STD, STREAM_HZ, UREnv
from .model import PlantParams
from .randomization import TRAIN_SPEEDS, sample_plant, sample_speed
from .references import figure_eight

CONTROL_HZ = 50.0
ACTION_SCALE = 0.5            # rad/s of velocity correction at |a| = 1
PREVIEW_H = 10
W_DACTION = 1e-6              # penalty on action changes (like the w_dtau term)
UNSAFE_JOINT_ERR = 0.5        # rad; beyond this the episode ends
MAX_STEP_COST = 50.0          # per-step reward floor (-50 ~ 0.22 m RMS error); also the
                              # per-remaining-step charge for an unsafe ending.
                              # (Was a flat 10: the first PPO run, Nov 20, learned to end
                              # episodes early because 10 < the cost of continuing.)


@functools.lru_cache(maxsize=None)
def _reference(speed: float):
    return figure_eight(speed=speed)


def build_obs(q, qd, t, ref, prev_action) -> np.ndarray:
    """Policy observation. Shared by training (URTrackingEnv) and evaluation
    (controllers.learned.PolicyController) so both see exactly the same inputs."""
    q_r, qd_r, _ = ref.at(t)
    q_prev, _ = ref.preview(t, PREVIEW_H, 1.0 / CONTROL_HZ)
    return np.concatenate([
        q_r - q, qd_r - qd, q, qd, (q_prev - q).ravel(), prev_action,
    ]).astype(np.float32)


class URTrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, speeds=TRAIN_SPEEDS, randomize: bool = True,
                 plant: PlantParams | None = None, sensor_noise_std: float = MEASURED_JOINT_NOISE_STD,
                 seed: int | None = None):
        super().__init__()
        self.speeds = tuple(speeds)
        self.randomize = randomize
        self.fixed_plant = plant
        self.noise = sensor_noise_std
        self.every = int(round(STREAM_HZ / CONTROL_HZ))
        obs_dim = 6 * 5 + 6 * PREVIEW_H  # err, err_d, q, qd, prev action, preview
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        self._np_random_seed = seed

    # -- plant sampling (domain randomization)
    def _sample_plant(self) -> PlantParams:
        if self.fixed_plant is not None or not self.randomize:
            return self.fixed_plant or PlantParams()
        return sample_plant(self.np_random)

    def _obs(self):
        o = self.sim._obs()  # one noisy measurement per decision
        return build_obs(o.q, o.qd, self.sim.data.time, self.ref, self.prev_action)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._np_random_seed)
        self._np_random_seed = None
        options = options or {}
        speed = options.get("speed", sample_speed(self.np_random) if self.speeds == TRAIN_SPEEDS
                            else float(self.np_random.choice(self.speeds)))
        self.ref = _reference(speed)
        self.plant = options.get("plant", self._sample_plant())
        self.sim = UREnv(plant=self.plant, mode="velocity", sensor_noise_std=self.noise,
                         seed=int(self.np_random.integers(1 << 31)))
        self.sim.reset(self.ref.q[0])
        self.prev_action = np.zeros(6)
        self.n_steps = int(self.ref.duration * CONTROL_HZ)
        self.k = 0
        info = {"speed": speed, "plant": self.plant}
        return self._obs(), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        cost = 0.0
        tcp_id = self.sim._tcp
        for _ in range(self.every):
            t = self.sim.data.time
            _, qd_r, _ = self.ref.at(t)
            self.sim._stream_step(qd_r + ACTION_SCALE * a)
            i = self.ref.index(self.sim.data.time)
            e = self.sim.data.site_xpos[tcp_id] - self.ref.p[i]
            cost += float(e @ e)          # same tracking term as episode_cost
        cost /= self.every
        cost += W_DACTION * float(np.sum((a - self.prev_action) ** 2))
        self.prev_action = a
        self.k += 1

        q_err = np.abs(self.ref.q[self.ref.index(self.sim.data.time)] - self.sim.data.qpos).max()
        unsafe = (not np.all(np.isfinite(self.sim.data.qpos))) or q_err > UNSAFE_JOINT_ERR
        reward = max(-cost * 1e3, -MAX_STEP_COST)   # mm^2-scale so PPO sees O(1) rewards
        if unsafe:
            reward -= MAX_STEP_COST * (self.n_steps - self.k + 1)
        terminated = bool(unsafe)
        truncated = self.k >= self.n_steps
        return self._obs(), reward, terminated, truncated, {"cost": cost}