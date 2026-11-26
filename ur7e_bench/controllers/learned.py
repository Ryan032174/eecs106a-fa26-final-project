"""Adapter that runs a trained RL policy through the shared UREnv.run harness,
so it is evaluated with exactly the same plant, references and metrics as the
classical controllers."""
from __future__ import annotations

import numpy as np

from ..policy_interface import CONTROL_HZ, build_obs, clip_action, interface_spec, update_integral, velocity_command
from .base import Controller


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
        # VecNormalize computes in float64, then casts the result to float32.
        # Rounding running statistics first changes inputs for low-noise joints.
        self.obs_mean = None if obs_mean is None else np.asarray(obs_mean, dtype=np.float64)
        self.obs_std = None if obs_var is None else np.sqrt(np.asarray(obs_var, dtype=np.float64) + eps)
        self.clip_obs = clip_obs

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
        return velocity_command(a, obs.t, ref)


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
    controller = PolicyController(model, name=name, obs_mean=vn.obs_rms.mean, obs_var=vn.obs_rms.var,
                                  clip_obs=vn.clip_obs, eps=vn.epsilon, interface=interface)
    controller.benchmark_config = config
    return controller
