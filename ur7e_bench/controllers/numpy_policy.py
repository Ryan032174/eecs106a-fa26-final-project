"""Run a trained PPO policy with NumPy only (no PyTorch / Stable-Baselines3).

The lab UR7e container has numpy but (very likely) no torch, so policies go to the
arm as a single .npz written by scripts/export_policy.py: the actor MLP's weights,
the VecNormalize observation statistics, and the training manifest (task, interface,
residual base and its gains). load_policy_npz() rebuilds the same PolicyController /
ResidualPolicyController the simulation benchmark evaluates, with a NumPy forward pass
that export_policy.py checks against the SB3 network before writing the file.

Compatible with numpy 1.21 / Python 3.10 (the lab container).
"""
from __future__ import annotations

import json

import numpy as np

ACTIVATIONS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.0)}


class NumpyMLPPolicy:
    """Deterministic actor of an SB3 MlpPolicy: hidden layers + action_net (the Gaussian mean)."""

    def __init__(self, weights, biases, activation: str = "tanh"):
        if len(weights) != len(biases) or len(weights) < 1:
            raise ValueError("need one bias per weight matrix")
        self.weights = [np.asarray(w, dtype=np.float64) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float64) for b in biases]
        self.act = ACTIVATIONS[activation]

    def predict(self, obs, deterministic: bool = True):
        x = np.asarray(obs, dtype=np.float64)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = self.act(w @ x + b)
        mean = self.weights[-1] @ x + self.biases[-1]
        return np.clip(mean, -1.0, 1.0).astype(np.float32), None


def load_policy_npz(path, name: str | None = None, base_rate_hz: float | None = None):
    """PolicyController or ResidualPolicyController from an exported .npz (no torch needed).

    base_rate_hz: run a residual policy's classical base at this rate (the hardware loop
    rate) instead of the rate it was tuned at; the policy still decides at 50 Hz."""
    from .learned import PolicyController, ResidualPolicyController

    data = np.load(path, allow_pickle=False)
    config = json.loads(str(data["config_json"]))
    n = int(data["n_layers"])
    policy = NumpyMLPPolicy([data[f"w{i}"] for i in range(n)], [data[f"b{i}"] for i in range(n)],
                            str(data["activation"]))
    stats = dict(obs_mean=data["obs_mean"], obs_var=data["obs_var"], clip_obs=float(data["clip_obs"]),
                 eps=float(data["eps"]))
    if config.get("residual_base"):
        from .factory import make_controller
        params = dict(config["residual_base_params"])
        if base_rate_hz is not None:
            params["rate_hz"] = float(base_rate_hz)
        base = make_controller(config["residual_base"], params)
        ctrl = ResidualPolicyController(base, policy, name=name or "PPO residual",
                                        scale=config.get("residual_scale", 0.5), **stats)
    else:
        ctrl = PolicyController(policy, name=name or "PPO", interface=config.get("policy_interface", "v1"), **stats)
        if config.get("feasible_ref"):   # trained on the feasible re-planned reference: track it here too (as load_ppo)
            from .factory import FeasibleReference
            lever = config.get("weights", {}).get("ori_lever_m", 0.0)
            ctrl = FeasibleReference(ctrl, max(lever ** 2, 1e-4))
    ctrl.benchmark_config = config
    return ctrl
