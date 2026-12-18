"""Gymnasium wrapper around the shared UREnv for RL training.

The actor keeps the original 90 observations and six residual actions. The FULL
velocity command is held at 50 Hz, including feedforward, exactly as in
PolicyController/UREnv.run. The last interval can be shorter.

The base benchmark cost is accumulated at 500 Hz and normalized by episode
length. Additional large negative rewards penalize the MPC speed/acceleration
constraints on the raw command, BEFORE servo clipping. With gamma=1, raw return
equals -metrics.ppo_episode_cost for the matching harness rollout. Failures
cannot improve return by avoiding future penalties. See docs/PPO_BENCHMARK.md.
"""
from __future__ import annotations

import functools

import gymnasium as gym
import numpy as np

from .env import MEASURED_JOINT_NOISE_STD, STREAM_HZ, SUBSTEPS, UNSAFE_JOINT_ERR, UREnv
from .metrics import MAX_STREAM_COST, PPO_REWARD_SCALE, completion_cost
from .constraints import (DEFAULT_CONSTRAINT_PENALTY, VelocityConstraintMonitor,
                          constraint_penalty, failure_constraint_penalty)
from .model import PlantParams
from .policy_interface import (ACTION_SCALE, CONTROL_HZ, PREVIEW_H, build_obs, clip_action, interface_spec,
                               torque_command,
                               update_integral, velocity_command)
from .randomization import TRAIN_SPEEDS, sample_plant, sample_speed
from .references import TASKS

from .tracking_reward import pure_tracking_reward

REWARD_SCALE = PPO_REWARD_SCALE


@functools.lru_cache(maxsize=None)
def _reference(speed: float, task: str = "figure8"):
    return TASKS[task](speed=speed)


# "shaped" training reward (see URTrackingEnv.shaped_reward); same form as the Nov 20-23
# reward that trained PPO to ~5-8 mm on the figure-8.
SHAPED_STEP_FLOOR = 50.0   # per-decision floor (~0.22 m RMS) and per-decision failure charge
SHAPED_VIOLATION = 1.0     # per MPC speed/acceleration constraint violation


class _WindowReport:
    """Constraint checks of one residual-mode decision window (several base ticks)."""

    def __init__(self, speed, acceleration):
        self.speed, self.acceleration = speed, acceleration

    @property
    def count(self):
        return int(np.count_nonzero(self.speed) + np.count_nonzero(self.acceleration))


class URTrackingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, speeds=TRAIN_SPEEDS, randomize: bool = True,
                 plant: PlantParams | None = None, sensor_noise_std: float = MEASURED_JOINT_NOISE_STD,
                 seed: int | None = None, task: str = "figure8", cost: str = "position",
                 reward_scale: float = REWARD_SCALE,
                 constraint_penalty_weight: float = DEFAULT_CONSTRAINT_PENALTY,
                 reward_mode: str = "shaped", interface: str = "v1",
                 residual_base: str | None = None, residual_params: dict | None = None,
                 residual_scale: float | None = None, feasible_ref: bool = False):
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
        if reward_mode not in ("shaped", "exact", "tracking", "tracking_shared_cost"):
            raise ValueError("unknown reward_mode: expected shaped, exact, tracking or tracking_shared_cost")
        if reward_mode in ("tracking", "tracking_shared_cost") and residual_base is not None:
            raise ValueError("reward_mode='tracking' is the direct-PPO tracking reward; not for residual RL")
        self.reward_mode = reward_mode
        self.constraint_penalty_weight = constraint_penalty_weight
        self.interface = interface
        # Residual RL: the policy adds a correction to a tuned classical controller
        # (controllers.learned.ResidualPolicyController; same object at evaluation).
        self.residual_base, self.residual_params = residual_base, dict(residual_params or {})
        self.residual_scale = residual_scale
        # feasible_ref: the policy tracks the same speed/acceleration-feasible re-planned joint
        # reference the "(feasible ref)" classical controllers track (observation, feedforward,
        # joint terms of the reward, joint guard); the cost and the tool-position target stay the
        # task path, exactly as for the classical controllers.
        self.feasible_ref = bool(feasible_ref)
        if self.feasible_ref and residual_base is not None:
            raise ValueError("feasible_ref is for direct RL (the residual's base chooses its own reference)")
        if residual_base is not None and interface != "v1":
            raise ValueError("residual RL uses the v1 observation at 50 Hz decisions")
        spec = interface_spec(interface)
        self.rate_hz, self.use_integral = spec["rate_hz"], spec["integral"]
        self.output = spec["output"]          # "velocity" or "torque" (UREnv mode)
        self.pd_target = bool(spec.get("pd_target", False))
        if self.output == "torque" and residual_base is not None:
            raise ValueError("residual RL is velocity-only")
        self._dyn = None
        if self.output == "torque":
            from .controllers.base import NominalDynamics
            self._dyn = NominalDynamics()
        self.every = int(round(STREAM_HZ / self.rate_hz))
        obs_dim = spec["obs_dim"]  # err, err_d, q, qd, preview, prev action (+ integral in v2)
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
        if self.residual_base is not None:
            return np.nan_to_num(self.residual.features(o, self.ref), nan=0.0, posinf=0.0, neginf=0.0)
        integ = None
        if self.use_integral:   # called once per decision (reset, then each step), like act()
            self.integ = update_integral(self.integ, o.q, o.t, self.track, 1.0 / self.rate_hz)
            integ = self.integ
        obs = build_obs(o.q, o.qd, o.t, self.track, self.prev_action, integ)
        return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed if seed is not None else self._np_random_seed)
        self._np_random_seed = None
        options = options or {}
        speed = options.get("speed")
        if speed is None:
            speed = (sample_speed(self.np_random) if self.speeds == TRAIN_SPEEDS
                     else float(self.np_random.choice(self.speeds)))
            if self.residual_base is not None or self.feasible_ref:
                speed = round(float(speed), 2)   # feasible plans are cached per reference (~1 s to plan)
        self.ref = options.get("reference")
        if self.ref is None:
            self.ref = _reference(float(speed), self.task)
        self.track = self.ref
        if self.feasible_ref:
            from .controllers.factory import planned_reference
            self.track = planned_reference(self.ref, max(self.ori_lever_m ** 2, 1e-4))
        self.plant = options.get("plant")
        if self.plant is None:
            self.plant = self._sample_plant()
        sim_seed = options.get("sim_seed")
        if sim_seed is None:
            sim_seed = int(self.np_random.integers(1 << 31))
        self.sim = UREnv(plant=self.plant, mode=self.output, sensor_noise_std=self.noise,
                         seed=sim_seed)
        self._last_obs = self.sim.reset(self.track.q[0])
        self.prev_action = np.zeros(6)
        self.integ = np.zeros(6)
        self.previous_tau = None
        if self.residual_base is not None:
            from .controllers.factory import make_controller
            from .controllers.learned import ResidualPolicyController
            kw = {} if self.residual_scale is None else {"scale": self.residual_scale}
            self.residual = ResidualPolicyController(make_controller(self.residual_base, self.residual_params), **kw)
            self.residual.reset(self.ref)
            self.base_every = int(round(STREAM_HZ / self.residual.rate_hz))
            self.constraint_monitor = VelocityConstraintMonitor(rate_hz=self.residual.rate_hz)
        else:
            self.constraint_monitor = VelocityConstraintMonitor(rate_hz=self.rate_hz)
        self.constraint_penalty_sum = 0.0
        self.total_stream_steps = int(round(self.ref.duration * STREAM_HZ))
        if self.total_stream_steps <= 0:
            raise ValueError("reference must contain at least one stream interval")
        self.n_steps = (self.total_stream_steps + self.every - 1) // self.every
        self.k = self.stream_steps = 0
        self.cost_sum = 0.0
        self._done = False
        info = {"speed": float(speed), "plant": self.plant}
        return self._obs(), info

    def shaped_reward(self, mean_cost: float, violations: int, failed: bool) -> float:
        """Training reward in "shaped" mode: the same shared objective, rescaled so PPO can learn it.

        The exact objective (reward_mode="exact") puts tracking (order 1e-2..1 per episode)
        and failures (order 1e6) six or more orders of magnitude apart; PPO then only learns
        "don't fail" (Nov 24 run: validation error rose 114 -> 140 mm). Here each policy
        decision is charged 1e3 x its mean shared stream cost (m^2: 10 mm RMS -> -0.1),
        floored at -SHAPED_STEP_FLOOR; each MPC-constraint violation costs
        SHAPED_VIOLATION; a failure costs the floor for every decision left, so ending early
        never pays. Checkpoints are still selected, and policies scored, on the exact
        shared objective (metrics.ppo_episode_cost); info[] always carries the exact terms."""
        reward = max(-1e3 * mean_cost, -SHAPED_STEP_FLOOR) - SHAPED_VIOLATION * violations
        if failed:
            remaining = max(0, int(np.ceil((self.total_stream_steps - self.stream_steps) / self.every)))
            reward -= SHAPED_STEP_FLOOR * (remaining + 1)
        return float(reward)

    def tracking_reward(self, action, previous_action, count: int, violations: int, failed: bool) -> float:
        """Training reward in "tracking" mode: tracking_reward.pure_tracking_reward (Marcos's
        circle-task reward: bonuses for joint, TCP-position and joint-velocity tracking,
        damped by action size/change and constraint violations; failure -5). It is evaluated
        on the true simulator state at the end of the decision window. Like "shaped", it is
        training-only: checkpoints are selected, and policies scored, on the exact shared
        objective (metrics.ppo_episode_cost)."""
        if failed:
            return pure_tracking_reward(None, None, None, None, None, None, None, None, 0.0, failed=True)
        d = self.sim.data
        t = self._last_obs.t
        q_ref, qd_ref, _ = self.track.at(t)
        return pure_tracking_reward(d.site_xpos[self.sim._tcp], self.ref.p[self.ref.index(t)],
                                    d.qpos, q_ref, d.qvel, qd_ref, action, previous_action,
                                    count / STREAM_HZ, violation_count=min(int(violations), 12))

    def _residual_window(self, a):
        """One 20 ms decision window in residual mode: the base controller runs at its own rate
        (same scheduling as UREnv.run), the held residual is added, the shared limiter applies."""
        self.residual.set_action(a)
        speed, accel = [], []
        self._residual_penalty = 0.0
        interval_cost, count, failure_reason = 0.0, 0, ""
        tick_dt = self.base_every / STREAM_HZ
        for _ in range(min(self.every, self.total_stream_steps - self.stream_steps)):
            if self.stream_steps % self.base_every == 0:
                self._command = np.asarray(self.residual.act(self._last_obs, self.ref), float)
                if not np.all(np.isfinite(self._command)):
                    failure_reason = "invalid_command"
                    break
                rep = self.constraint_monitor.check(self._command, self._last_obs.qd, offset=self.residual.delta)
                speed.append(rep.speed)
                accel.append(rep.acceleration)
                self._residual_penalty += constraint_penalty(rep.count, tick_dt, self.constraint_penalty_weight)
            tau, _ = self.sim._stream_step(self._command)
            self._last_obs = self.sim._obs()
            c = self.sim.sample_cost(self.ref, tau, self.previous_tau, self.ori_lever_m)
            self.previous_tau = tau.copy()
            interval_cost += c if np.isfinite(c) and c < MAX_STREAM_COST else MAX_STREAM_COST
            count += 1
            self.stream_steps += 1
            failure_reason = self.sim.check_failure(self.ref, c, True, self.residual.tracked_reference)
            if failure_reason:
                break
        report = _WindowReport(np.array(speed, bool).reshape(-1, 6), np.array(accel, bool).reshape(-1, 6))
        return report, count, interval_cost, failure_reason

    def step(self, action):
        if self._done:
            raise RuntimeError("reset before stepping a completed episode")
        a = clip_action(action)
        failure_reason = "" if np.all(np.isfinite(a)) else "invalid_command"
        interval_cost = 0.0
        count = 0
        report = None
        if self.residual_base is not None and not failure_reason:
            report, count, interval_cost, failure_reason = self._residual_window(a)
        elif not failure_reason:
            if self.output == "torque":
                # No servo-acceleration constraint on the torque interface (UREnv.run monitors
                # velocity mode only); the robot's protective stop is a failure (check_failure).
                o = self._last_obs
                command = torque_command(a, o.t, self.track, self._dyn, o.q, o.qd, self.pd_target)
                report = None
            else:
                command = velocity_command(a, self._last_obs.t, self.track)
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
                failure_reason = self.sim.check_failure(self.ref, c, True,
                                                        self.track if self.feasible_ref else None)
                if failure_reason:
                    break
        self.cost_sum += interval_cost
        previous_action = self.prev_action
        self.prev_action = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        self.k += 1
        failed = bool(failure_reason)
        self._done = failed or self.stream_steps >= self.total_stream_steps
        step_objective = interval_cost / self.total_stream_steps
        if failed:
            step_objective += completion_cost(0.0, self.total_stream_steps, self.stream_steps, True)
        violations = report.count if report is not None else 0
        if self.residual_base is not None:
            penalty = self._residual_penalty      # summed per base tick, as UREnv.run's rollout scoring does
        else:
            penalty = constraint_penalty(violations, count / STREAM_HZ, self.constraint_penalty_weight)
        self.constraint_penalty_sum += penalty
        failure_penalty = (failure_constraint_penalty(self.total_stream_steps, self.stream_steps,
                                                     STREAM_HZ, self.constraint_penalty_weight)
                           if failed else 0.0)
        if self.reward_mode == "exact":
            reward = -self.reward_scale * step_objective - penalty - failure_penalty
        elif self.reward_mode == "tracking":
            reward = self.tracking_reward(self.prev_action, previous_action, count, violations, failed)
        elif self.reward_mode == "tracking_shared_cost":
            from .tracking_reward import multiscale_tracking_reward
            reward = multiscale_tracking_reward(interval_cost / count if count else 0.0,
                                               count / STREAM_HZ, violations, failed)
        else:
            reward = self.shaped_reward(interval_cost / count if count else 0.0, violations, failed)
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
                        episode_stream_steps=self.stream_steps,
                        expected_stream_steps=self.total_stream_steps)
        # Natural task completion is terminal; SB3 must not bootstrap past it.
        return self._obs(), float(reward), self._done, False, info
