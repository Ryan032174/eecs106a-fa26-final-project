"""Adapter that runs a trained RL policy through the shared UREnv.run harness,
so it is evaluated with exactly the same plant, references and metrics as the
classical controllers."""
from __future__ import annotations

import numpy as np

from ..policy_interface import (ACTION_SCALE, CONTROL_HZ, build_obs, clip_action, interface_spec,
                                torque_command, update_integral, velocity_command)
from .base import Controller
from .limiter import ServoLimiter


class PolicyController(Controller):
    """Wraps any policy with predict(obs, deterministic=True) -> (action, state),
    e.g. a Stable-Baselines3 model. Output: qd_ref + ACTION_SCALE * action."""

    output = "velocity"
    rate_hz = CONTROL_HZ

    def __init__(self, policy, name: str = "PPO", obs_mean=None, obs_var=None,
                 clip_obs: float = 10.0, eps: float = 1e-8, interface: str = "v1"):
        """obs_mean/obs_var: the training-time observation normalization
        (VecNormalize.obs_rms); without them a policy trained on normalized
        observations sees garbage."""
        self.policy = policy
        self.name = name
        self.interface = interface
        spec = interface_spec(interface)
        self.rate_hz, self.use_integral = spec["rate_hz"], spec["integral"]
        self.output = spec["output"]   # "torque" for the t1/t2 interfaces: gravity-free torque command
        self.pd_target = bool(spec.get("pd_target", False))
        self._dyn = None
        if self.output == "torque":
            from .base import NominalDynamics
            self._dyn = NominalDynamics()
        # VecNormalize computes in float64, then casts the result to float32.
        # Rounding running statistics first changes inputs for low-noise joints.
        self.obs_mean = None if obs_mean is None else np.asarray(obs_mean, dtype=np.float64)
        self.obs_var = None if obs_var is None else np.asarray(obs_var, dtype=np.float64)
        self.obs_std = None if obs_var is None else np.sqrt(self.obs_var + eps)
        self.clip_obs, self.eps = clip_obs, eps

    def reset(self, ref):
        self.prev_action = np.zeros(6)
        self.integ = np.zeros(6)

    def act(self, obs, ref):
        integ = None
        if self.use_integral:
            self.integ = update_integral(self.integ, obs.q, obs.t, ref, 1.0 / self.rate_hz)
            integ = self.integ
        o = build_obs(obs.q, obs.qd, obs.t, ref, self.prev_action, integ)
        if self.obs_mean is not None:
            o = np.clip((o - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs).astype(np.float32)
        a, _ = self.policy.predict(o, deterministic=True)
        a = clip_action(a)
        self.prev_action = a
        if self.output == "torque":
            return torque_command(a, obs.t, ref, self._dyn, obs.q, obs.qd, self.pd_target)
        return velocity_command(a, obs.t, ref)


RESIDUAL_SCALE = 0.05   # rad/s per unit action: corrections to a sub-mm controller are small (plain PPO: 0.5)


class ResidualPolicyController(PolicyController):
    """Residual RL: a tuned classical velocity controller plus a learned correction.

    Command = limiter(base(obs) + scale * a), with a decided at 50 Hz (held between
    decisions) and the base running at its own rate. The final command goes through the
    same ServoLimiter every velocity controller uses, and the base's own observer is told
    the command actually sent. Features are the v1 90-dimensional observation, built
    against the reference the base tracks (the feasible plan for a "(feasible ref)" base).

    The training env (URTrackingEnv residual mode) drives this same object with
    set_action(), so training and evaluation run identical code.
    """

    def __init__(self, base: Controller, policy=None, name: str = "PPO residual", obs_mean=None, obs_var=None,
                 clip_obs: float = 10.0, eps: float = 1e-8, scale: float = RESIDUAL_SCALE):
        super().__init__(policy, name=name, obs_mean=obs_mean, obs_var=obs_var, clip_obs=clip_obs, eps=eps,
                         interface="v1")
        if getattr(base, "output", "velocity") != "velocity":
            raise ValueError("residual RL wraps a velocity-interface controller")
        self.base = base
        self.rate_hz = float(base.rate_hz)
        if self.rate_hz < CONTROL_HZ:
            raise ValueError(f"base rate {self.rate_hz} Hz is below the {CONTROL_HZ} Hz decision rate")
        self.scale = float(scale)
        self.limiter = ServoLimiter()
        self.external_action = None

    @property
    def tracked_reference(self):
        return getattr(self.base, "tracked_reference", None)

    @property
    def delta(self):
        return self.limiter.delta

    def reset(self, ref):
        super().reset(ref)
        self.base.reset(ref)
        self.limiter.reset(self.rate_hz)
        self.held = np.zeros(6)
        self.next_decision_t = -np.inf

    def features(self, obs, ref):
        tracked = self.tracked_reference
        return build_obs(obs.q, obs.qd, obs.t, tracked if tracked is not None else ref, self.prev_action)

    def set_action(self, action):
        """Training: the next decision uses this action instead of querying a policy."""
        self.external_action = clip_action(action)

    def act(self, obs, ref):
        # Decide by time, every 1/CONTROL_HZ s: identical to counting base ticks in simulation
        # (500 Hz stream), and still 50 Hz when the hardware loop runs the base at 100-125 Hz.
        if obs.t >= self.next_decision_t - 1e-6:
            if self.external_action is not None:
                a = self.external_action
            else:
                o = self.features(obs, ref)
                if self.obs_mean is not None:
                    o = np.clip((o - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs).astype(np.float32)
                a, _ = self.policy.predict(o, deterministic=True)
                a = clip_action(a)
            self.held = np.asarray(a, float)
            self.prev_action = self.held
            self.next_decision_t = (obs.t if not np.isfinite(self.next_decision_t) else self.next_decision_t) \
                + 1.0 / CONTROL_HZ
        u = self.limiter.apply(np.asarray(self.base.act(obs, ref), float) + self.scale * self.held, obs.qd)
        base_limiter = getattr(self.base, "limiter", None)
        if base_limiter is not None and getattr(base_limiter, "u_prev", None) is not None:
            base_limiter.u_prev = u.copy()   # the base's offset observer must see the command actually sent
        return u

    def notify_sent(self, u):
        """Command actually sent after an outside limiter (hardware session): this limiter's and
        the base's offset observers must see that one."""
        self.limiter.notify_sent(u)
        if hasattr(self.base, "notify_sent"):
            self.base.notify_sent(u)
        elif getattr(self.base, "limiter", None) is not None:
            self.base.limiter.notify_sent(u)


def load_ppo(seed: int = 0, results_dir=None, name: str = "PPO", *,
             expected_task=None, expected_cost=None) -> PolicyController:
    """Load results/ppo_seed{seed}.zip and its VecNormalize statistics as a controller
    (needs stable-baselines3)."""
    import pathlib
    import pickle
    import hashlib
    import json

    from stable_baselines3 import PPO
    from ..metrics import COST_PROTOCOL

    d = pathlib.Path(results_dir) if results_dir else pathlib.Path(__file__).resolve().parents[2] / "results"
    prefix = d / f"ppo_seed{seed}"
    config = {}
    pair_path = prefix.with_name(prefix.name + "_checkpoint.json")
    if pair_path.exists():
        pair = json.loads(pair_path.read_text(encoding="utf-8"))
        config = pair["config"]
        if config.get("cost_protocol") != COST_PROTOCOL:
            raise ValueError("PPO checkpoint uses a different benchmark cost protocol")
        for key, expected in (("task", expected_task), ("cost", expected_cost)):
            if expected is not None and config[key] != expected:
                raise ValueError(f"PPO checkpoint {key}={config[key]}, expected {expected}")
        for path, key in ((prefix.with_suffix(".zip"), "policy_sha256"),
                          (prefix.with_name(prefix.name + "_vecnorm.pkl"), "vecnorm_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != pair[key]:
                raise ValueError(f"checkpoint/statistics pair checksum mismatch: {path}")
    elif expected_task is not None or expected_cost is not None:
        raise ValueError("PPO checkpoint has no benchmark manifest; retrain with the shared cost")
    model = PPO.load(prefix.with_suffix(".zip"), device="cpu")
    with open(prefix.with_name(prefix.name + "_vecnorm.pkl"), "rb") as f:
        vn = pickle.load(f)
    interface = config.get("policy_interface", "v1")
    dim = interface_spec(interface)["obs_dim"]
    if model.observation_space.shape != (dim,) or model.action_space.shape != (6,):
        raise ValueError(f"checkpoint does not match the {interface} {dim}-observation/6-action interface")
    if not vn.norm_obs or vn.obs_rms.mean.shape != (dim,):
        raise ValueError(f"checkpoint requires matching {dim}-dimensional observation normalization")
    if config.get("residual_base"):
        from .factory import make_controller
        base = make_controller(config["residual_base"], config["residual_base_params"])
        controller = ResidualPolicyController(base, model, name=name, obs_mean=vn.obs_rms.mean,
                                              obs_var=vn.obs_rms.var, clip_obs=vn.clip_obs, eps=vn.epsilon,
                                              scale=config.get("residual_scale", 0.5))
    else:
        controller = PolicyController(model, name=name, obs_mean=vn.obs_rms.mean, obs_var=vn.obs_rms.var,
                                      clip_obs=vn.clip_obs, eps=vn.epsilon, interface=interface)
        if config.get("feasible_ref"):   # trained on the feasible re-planned reference: track it here too
            from .factory import FeasibleReference
            lever = config.get("weights", {}).get("ori_lever_m", 0.0)
            controller = FeasibleReference(controller, max(lever ** 2, 1e-4))
    controller.benchmark_config = config
    return controller
