"""Restore SAC checkpoints for the unchanged integration benchmark interface."""
import hashlib
import json
from pathlib import Path
import pickle

from ur7e_bench.controllers.learned import PolicyController
from ur7e_bench.metrics import COST_PROTOCOL
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL
from ur7e_bench.policy_interface import interface_spec

BENCHMARK_PROFILE = "integration-shared-v1"


def load_sac(models_dir=None, seed=0, task="figure8", cost="position", final=False,
             allow_experimental=False):
    from stable_baselines3 import SAC

    directory = Path(models_dir) if models_dir is not None else Path(__file__).parent / "models/frozen"
    run = f"{task}_seed{seed}" if allow_experimental else f"{task}_{cost}_seed{seed}"
    prefix = directory / run / f"sac_seed{seed}{'_final' if final else ''}"
    pair = json.loads(prefix.with_name(prefix.name + "_checkpoint.json").read_text(encoding="utf-8"))
    config = pair["config"]
    if config.get("algorithm") != "SAC" or config.get("cost_protocol") != COST_PROTOCOL:
        raise ValueError("checkpoint must be SAC with the current benchmark protocol")
    if config.get("task") != task or config.get("cost") != cost:
        raise ValueError("checkpoint task/cost does not match the requested evaluation")
    experimental = config.get("reward_profile") == "tracking-v3"
    if experimental and not allow_experimental:
        raise ValueError("tracking-v3 is experimental; explicitly opt in for diagnostic scoring")
    if not experimental and config.get("benchmark_profile") != BENCHMARK_PROFILE:
        raise ValueError("checkpoint has no integration benchmark profile")
    if config.get("constraint_protocol") != CONSTRAINT_PROTOCOL:
        raise ValueError("checkpoint uses a different constraint protocol")
    norm_path = prefix.with_name(prefix.name + "_vecnorm.pkl")
    for path, key in ((prefix.with_suffix(".zip"), "policy_sha256"), (norm_path, "vecnorm_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pair[key]:
            raise ValueError(f"checkpoint/statistics checksum mismatch: {path}")
    model = SAC.load(prefix.with_suffix(".zip"), device="cpu")
    with norm_path.open("rb") as handle:
        normalization = pickle.load(handle)
    if experimental:
        if config.get("control_config", {}).get("mode") != "pure_ppo" or normalization.norm_obs:
            raise ValueError("invalid experimental checkpoint interface")
        from ppo.experimental_controller import PolicyController as ExperimentalController
        controller = ExperimentalController(model, name="SAC experimental", control_config=config["control_config"])
        dim = 90
    else:
        interface = config.get("policy_interface", "v1")
        dim = interface_spec(interface)["obs_dim"]
        if not normalization.norm_obs or normalization.obs_rms.mean.shape != (dim,):
            raise ValueError("SAC checkpoint requires matching running observation statistics")
        controller = PolicyController(model, name="SAC", interface=interface,
                                      obs_mean=normalization.obs_rms.mean, obs_var=normalization.obs_rms.var,
                                      clip_obs=normalization.clip_obs, eps=normalization.epsilon)
    if model.observation_space.shape != (dim,) or model.action_space.shape != (6,):
        raise ValueError("SAC checkpoint observation/action spaces do not match its interface")
    controller.benchmark_config = config
    controller.checkpoint_info = pair
    return controller
