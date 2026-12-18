"""Restore residual SAC with its exact base controller and observation statistics."""
from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np

from residual_sac import BENCHMARK_PROFILE
from rl_results.benchmark import sha


def checkpoint_pair(models_dir, seed=0, task="figure8", cost="position", final=False):
    from ur7e_bench.constraints import CONSTRAINT_PROTOCOL
    from ur7e_bench.metrics import COST_PROTOCOL
    prefix = Path(models_dir) / f"{task}_{cost}_seed{seed}" / f"sac_seed{seed}{'_final' if final else ''}"
    pair = json.loads(prefix.with_name(prefix.name + "_checkpoint.json").read_text(encoding="utf-8"))
    config = pair["config"]
    expected = dict(algorithm="SAC", benchmark_profile=BENCHMARK_PROFILE, task=task, cost=cost, seed=seed,
                    mode="velocity", cost_protocol=COST_PROTOCOL, constraint_protocol=CONSTRAINT_PROTOCOL,
                    policy_interface="v1", rate_hz=50.0, base_rate_hz=500.0, stream_hz=500, physics_dt=0.001,
                    constraint_penalty_weight=1000.0, observation_dim=90, action_dim=6, norm_obs=True)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"residual SAC {key}={config.get(key)!r}, expected {value!r}")
    scale = config.get("residual_scale", 0)
    if (not config.get("residual_base") or not isinstance(config.get("residual_base_params"), dict)
            or not np.isfinite(scale) or scale <= 0 or config.get("action_scale") != scale):
        raise ValueError("invalid residual SAC base or action scale")
    if config.get("reward_mode") not in ("shaped", "tracking"):
        raise ValueError("unknown residual SAC training reward")
    expected_reward = "residual-shared-cost-mm-v1" if config["reward_mode"] == "tracking" else "shaped"
    if config.get("training_reward_profile") != expected_reward:
        raise ValueError("residual SAC training reward profile does not match its declared version")
    for path, key in ((prefix.with_suffix(".zip"), "policy_sha256"),
                      (prefix.with_name(prefix.name + "_vecnorm.pkl"), "vecnorm_sha256")):
        if sha(path) != pair[key]:
            raise ValueError(f"checkpoint/statistics checksum mismatch: {path}")
    return prefix, pair


def load_residual_sac(models_dir, seed=0, task="figure8", cost="position", final=False):
    from stable_baselines3 import SAC
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.controllers.learned import ResidualPolicyController
    prefix, pair = checkpoint_pair(models_dir, seed, task, cost, final)
    config = pair["config"]
    model = SAC.load(prefix.with_suffix(".zip"), device="cpu")
    if model.num_timesteps != pair["timesteps"]:
        raise ValueError("residual SAC checkpoint transition count does not match the saved model")
    with prefix.with_name(prefix.name + "_vecnorm.pkl").open("rb") as handle:
        norm = pickle.load(handle)
    if (not norm.norm_obs or norm.obs_rms.mean.shape != (90,)
            or norm.obs_rms.var.shape != (90,) or not np.all(np.isfinite(norm.obs_rms.mean))
            or not np.all(np.isfinite(norm.obs_rms.var)) or np.any(norm.obs_rms.var < 0)):
        raise ValueError("residual SAC requires matching finite 90-dimensional observation statistics")
    if model.observation_space.shape != (90,) or model.action_space.shape != (6,):
        raise ValueError("residual SAC observation/action spaces do not match v1")
    if (not np.isfinite(norm.clip_obs) or norm.clip_obs != config["clip_obs"]
            or not np.isfinite(norm.epsilon) or norm.epsilon <= 0):
        raise ValueError("residual SAC observation normalization settings do not match the configuration")
    base = make_controller(config["residual_base"], config["residual_base_params"], mode="velocity")
    if base.output != "velocity" or base.rate_hz != 500.0:
        raise ValueError("residual SAC requires a velocity base at 500 Hz")
    controller = ResidualPolicyController(base, model, name="SAC residual", scale=config["residual_scale"],
                    obs_mean=norm.obs_rms.mean, obs_var=norm.obs_rms.var,
                    clip_obs=norm.clip_obs, eps=norm.epsilon)
    controller.benchmark_config = config
    controller.checkpoint_info = pair
    return controller
