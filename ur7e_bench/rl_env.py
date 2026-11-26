"""Gymnasium wrapper around the shared UREnv for RL training.

The actor has 90 observations and six actions, with their mapping saved in the
checkpoint configuration. Direct pure PPO supplies the complete velocity command;
legacy profiles retain reference feedforward. Commands are held at 50 Hz exactly
as in PolicyController/UREnv.run. The last interval can be shorter.

Benchmark cost is accumulated at 500 Hz and normalized by episode length.
The legacy benchmark reward adds large speed/acceleration penalties before servo
clipping. Its undiscounted return equals -metrics.ppo_episode_cost. Pure PPO uses
bounded dense tracking rewards instead, while retaining the same physical metrics
and failure guards. See docs/PPO_BENCHMARK.md.
"""
from __future__ import annotations

import functools

import gymnasium as gym
import numpy as np

from .env import STREAM_HZ, SUBSTEPS, UNSAFE_JOINT_ERR, UREnv
from .metrics import MAX_STREAM_COST, PPO_REWARD_SCALE, completion_cost
from .constraints import (DEFAULT_CONSTRAINT_PENALTY, VelocityConstraintMonitor,
                          constraint_penalty, failure_constraint_penalty)
from .model import PlantParams
from .policy_interface import ACTION_SCALE, CONTROL_HZ, PREVIEW_H, build_obs, clip_action, TrackingCommand
from .randomization import TRAIN_SPEEDS, sample_plant, sample_speed
from .references import TASKS

REWARD_SCALE = PPO_REWARD_SCALE


@functools.lru_cache(maxsize=None)
def _reference(speed: float, task: str = "figure8"):
    return TASKS[task](speed=speed)


class URTrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, speeds=TRAIN_SPEEDS, randomize: bool = True,
                 plant: PlantParams | None = None, sensor_noise_std: float = 1e-4,
                 seed: int | None = None, task: str = "figure8", cost: str = "position",
                 reward_scale: float = REWARD_SCALE,
                 constraint_penalty_weight: float = DEFAULT_CONSTRAINT_PENALTY,
                 control_config=None, reward_profile="benchmark",
                 episode_steps=None, random_start_probability=0.0, initial_error_std=0.0,
                 plant_refresh_episodes=1):
        super().__init__()
        if task not in TASKS or cost not in ("position", "pose"):
            raise ValueError("unknown task or cost")
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        if not np.isfinite(constraint_penalty_weight) or constraint_penalty_weight < 0:
            raise ValueError("constraint_penalty_weight must be finite and nonnegative")
        self.speeds = tuple(speeds)
        self.randomize = randomize
        self.fixed_plant = plant
        self.noise = sensor_noise_std
        self.task, self.cost = task, cost
        self.ori_lever_m = 0.1 if cost == "pose" else 0.0
        self.reward_scale = reward_scale
        self.constraint_penalty_weight = constraint_penalty_weight
        if reward_profile not in ("benchmark", "tracking-mm-v2", "tracking-v3"):
            raise ValueError("unknown training reward profile")
        self.reward_profile = reward_profile
        self.commander = TrackingCommand(control_config)
        if episode_steps is not None and (int(episode_steps) != episode_steps or episode_steps <= 0):
            raise ValueError("episode_steps must be a positive integer")
        if not 0 <= random_start_probability <= 1 or not np.isfinite(initial_error_std) or initial_error_std < 0:
            raise ValueError("invalid training reset distribution")
        self.episode_steps = episode_steps
        self.random_start_probability = random_start_probability
        self.initial_error_std = initial_error_std
        if int(plant_refresh_episodes) != plant_refresh_episodes or plant_refresh_episodes <= 0:
            raise ValueError("plant_refresh_episodes must be a positive integer")
        self.plant_refresh_episodes = plant_refresh_episodes
        self._plant_episodes = 0
        self.every = int(round(STREAM_HZ / CONTROL_HZ))
        obs_dim = 6 * 5 + 6 * PREVIEW_H  # err, err_d, q, qd, prev action, preview
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        self._np_random_seed = seed
        self._done = True

    # -- plant sampling (domain randomization)
    def _sample_plant(self) -> PlantParams:
        if self.fixed_plant is not None or not self.randomize:
            return self.fixed_plant or PlantParams()
        return sample_plant(self.np_random)

    def _obs(self):
        # Consume the same measurement stream as UREnv.run, including samples
        # between decisions. Do not draw additional noise when building features.
        o = self._last_obs
        obs = build_obs(o.q, o.qd, o.t, self.ref, self.prev_action, self.commander.config)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._np_random_seed)
        self._np_random_seed = None
        options = options or {}
        speed = options.get("speed")
        if speed is None:
            speed = (sample_speed(self.np_random) if self.speeds == TRAIN_SPEEDS
                     else float(self.np_random.choice(self.speeds)))
        self.ref = options.get("reference")
        if self.ref is None:
            self.ref = _reference(float(speed), self.task)
        new_plant = (seed is not None or not hasattr(self, "sim") or "plant" in options
                     or self._plant_episodes >= self.plant_refresh_episodes)
        if new_plant:
            self.plant = options.get("plant")
            if self.plant is None:
                self.plant = self._sample_plant()
            self._plant_episodes = 0
        sim_seed = options.get("sim_seed")
        if sim_seed is None:
            sim_seed = int(self.np_random.integers(1 << 31))
        if new_plant:
            self.sim = UREnv(plant=self.plant, mode="velocity", sensor_noise_std=self.noise,
                             seed=sim_seed)
        else:
            self.sim.rng = np.random.default_rng(sim_seed)
        self._plant_episodes += 1
        start_time = float(options.get("start_time", 0.0))
        random_start = self.random_start_probability > 0 and self.np_random.random() < self.random_start_probability
        if random_start and "start_time" not in options:
            last_start = max(0, int((self.ref.duration - 0.5) * CONTROL_HZ))
            start_time = float(self.np_random.integers(last_start + 1)) / CONTROL_HZ
        if not np.isfinite(start_time) or not 0 <= start_time < self.ref.duration:
            raise ValueError("start_time must be within the reference")
        q0, qd0, _ = self.ref.at(start_time)
        q0, qd0 = q0.copy(), qd0.copy() if start_time > 0 else np.zeros(6)
        if random_start:
            q0 += self.np_random.normal(0, self.initial_error_std, 6)
            qd0 += self.np_random.normal(0, self.initial_error_std * 2, 6)
        self._last_obs = self.sim.reset(q0, qd0)
        self.sim.data.time = start_time
        self._last_obs.t = start_time
        self.start_time = start_time
        self.prev_action = np.zeros(6)
        self.commander.reset()
        self.learning_return = 0.0
        self.previous_tau = None
        self.constraint_monitor = VelocityConstraintMonitor(rate_hz=CONTROL_HZ)
        self.constraint_penalty_sum = 0.0
        remaining_steps = int(round((self.ref.duration - start_time) * STREAM_HZ))
        self.total_stream_steps = (remaining_steps if self.episode_steps is None else
                                   min(remaining_steps, self.episode_steps * self.every))
        self.ends_at_reference_end = self.total_stream_steps == remaining_steps
        if self.total_stream_steps <= 0:
            raise ValueError("reference must contain at least one stream interval")
        self.n_steps = (self.total_stream_steps + self.every - 1) // self.every
        self.k = self.stream_steps = 0
        self.cost_sum = 0.0
        self._done = False
        info = {"speed": float(speed), "plant": self.plant, "start_time": start_time}
        return self._obs(), info

    def step(self, action):
        if self._done:
            raise RuntimeError("reset before stepping a completed episode")
        a = clip_action(action)
        failure_reason = "" if np.all(np.isfinite(a)) else "invalid_command"
        previous_residual = self.commander.residual.copy()
        previous_action = self.prev_action.copy()
        command = self.commander.command(a, self._last_obs.q, self._last_obs.qd,
                                         self._last_obs.t, self.ref)
        interval_cost = 0.0
        count = 0
        report = None
        if not failure_reason:
            report = self.constraint_monitor.check(command, self._last_obs.qd)
            for _ in range(min(self.every, self.total_stream_steps - self.stream_steps)):
                tau, _ = self.sim._stream_step(command)
                self._last_obs = self.sim._obs()
                c = self.sim.sample_cost(self.ref, tau, self.previous_tau, self.ori_lever_m)
                self.previous_tau = tau.copy()
                # A failed sample has infinite benchmark cost. Its finite PPO
                # surrogate is bounded, including overflow of inverse dynamics.
                interval_cost += c if np.isfinite(c) and c < MAX_STREAM_COST else MAX_STREAM_COST
                count += 1
                self.stream_steps += 1
                failure_reason = self.sim.check_failure(self.ref, c)
                if failure_reason:
                    break
        self.cost_sum += interval_cost
        self.prev_action = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        self.k += 1
        failed = bool(failure_reason)
        self._done = failed or self.stream_steps >= self.total_stream_steps
        step_objective = interval_cost / self.total_stream_steps
        if failed:
            step_objective += completion_cost(0.0, self.total_stream_steps, self.stream_steps, True)
        violations = report.count if report is not None else 0
        penalty = constraint_penalty(violations, count / STREAM_HZ, self.constraint_penalty_weight)
        self.constraint_penalty_sum += penalty
        failure_penalty = (failure_constraint_penalty(self.total_stream_steps, self.stream_steps,
                                                     STREAM_HZ, self.constraint_penalty_weight)
                           if failed else 0.0)
        reward = -self.reward_scale * step_objective - penalty - failure_penalty
        if self.reward_profile == "tracking-mm-v2":
            from .tracking_reward import tracking_reward
            index = self.ref.index(self.sim.data.time)
            reward = tracking_reward(
                self.sim.data.site_xpos[self.sim._tcp], self.ref.p[index],
                self.sim.data.qpos, self.ref.q[index],
                self.commander.residual, previous_residual, count / STREAM_HZ,
                violation_count=violations, failed=failed,
                remaining_decisions=(self.total_stream_steps - self.stream_steps) / self.every)
        elif self.reward_profile == "tracking-v3":
            from .tracking_reward import pure_tracking_reward
            index = self.ref.index(self.sim.data.time)
            reward = pure_tracking_reward(
                self.sim.data.site_xpos[self.sim._tcp], self.ref.p[index],
                self.sim.data.qpos, self.ref.q[index], self.sim.data.qvel, self.ref.qd[index],
                a, previous_action, count / STREAM_HZ, violation_count=violations, failed=failed)
        self.learning_return += reward
        info = {"cost": interval_cost / count if count else 0.0,
                "constraint_penalty": penalty, "failure_constraint_penalty": failure_penalty,
                "speed_constraint_count": int(np.count_nonzero(report.speed)) if report is not None else 0,
                "acceleration_constraint_count": int(np.count_nonzero(report.acceleration)) if report is not None else 0,
                "stream_steps": count, "physics_steps": count * SUBSTEPS,
                "simulated_time_s": count / STREAM_HZ,
                "failed": failed, "failure_reason": failure_reason}
        if self._done:
            training_cost = completion_cost(self.cost_sum, self.total_stream_steps, self.stream_steps, failed)
            info.update(episode_cost=np.inf if failed else self.cost_sum / self.total_stream_steps,
                        training_episode_cost=training_cost,
                        ppo_episode_cost=self.reward_scale * training_cost + self.constraint_penalty_sum + failure_penalty,
                        learning_episode_return=self.learning_return,
                        episode_stream_steps=self.stream_steps,
                        expected_stream_steps=self.total_stream_steps)
        # Training fragments bootstrap at their time limit; actual completion
        # and failures are terminal. Full benchmark episodes are never cut short.
        terminated = failed or (self._done and self.ends_at_reference_end)
        truncated = self._done and not terminated
        return self._obs(), float(reward), terminated, truncated, info
