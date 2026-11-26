"""Restore a verified SAC checkpoint as a shared-harness tracking controller."""
import hashlib
import json
from pathlib import Path
import pickle

from ur7e_bench.controllers.learned import PolicyController
from ur7e_bench.metrics import COST_PROTOCOL


def load_sac(models_dir=None, seed=0, task="circle", final=False):
    from stable_baselines3 import SAC

    directory = Path(models_dir) if models_dir is not None else Path(__file__).parent / "models"
    prefix = directory / f"{task}_seed{seed}" / f"sac_seed{seed}{'_final' if final else ''}"
    pair = json.loads(prefix.with_name(prefix.name + "_checkpoint.json").read_text(encoding="utf-8"))
    config = pair["config"]
    if config.get("algorithm") != "SAC" or config.get("cost_protocol") != COST_PROTOCOL:
        raise ValueError("checkpoint must be SAC with the current benchmark protocol")
    if config.get("task") != task or config.get("control_config", {}).get("mode") != "pure_ppo":
        raise ValueError("checkpoint has an incompatible task or direct-velocity interface")
    norm_path = prefix.with_name(prefix.name + "_vecnorm.pkl")
    for path, key in ((prefix.with_suffix(".zip"), "policy_sha256"), (norm_path, "vecnorm_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pair[key]:
            raise ValueError(f"checkpoint/statistics checksum mismatch: {path}")
    model = SAC.load(prefix.with_suffix(".zip"), device="cpu")
    with norm_path.open("rb") as handle:
        normalization = pickle.load(handle)
    if normalization.norm_obs or model.observation_space.shape != (90,) or model.action_space.shape != (6,):
        raise ValueError("SAC checkpoint must use the fixed 90-input/6-action interface")
    controller = PolicyController(model, name="SAC", control_config=config["control_config"])
    controller.benchmark_config = config
    return controller
