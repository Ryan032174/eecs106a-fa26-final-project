"""Score residual SAC and its exact embedded base on the shared benchmark episodes."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rl_results.benchmark import (SPEEDS, activate_benchmark, checkout_commit, clean, relative,
                                  sha, summarize, write)


def score(models_dir, out_dir, *, seed=0, task="figure8", cost=None, benchmark_root=None):
    benchmark_root = activate_benchmark(benchmark_root or ROOT)
    import numpy as np
    import torch
    from residual_sac.controller import load_residual_sac
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD
    from ur7e_bench.metrics import COST_PROTOCOL, tracking_metrics, episode_cost, ppo_episode_cost
    from ur7e_bench.constraints import CONSTRAINT_PROTOCOL
    from ur7e_bench.model import PlantParams
    from ur7e_bench.randomization import OOD_PAYLOAD_KG, sample_plant
    from ur7e_bench.references import TASKS

    torch.set_num_threads(1)
    cost = cost or ("pose" if task == "wrist" else "position")
    out_dir = Path(out_dir).resolve()
    if out_dir == ROOT / "results" or out_dir == benchmark_root / "results":
        raise ValueError("choose a report folder separate from the frozen benchmark results")
    residual = load_residual_sac(models_dir, seed, task, cost)
    config = residual.benchmark_config
    controllers = [("base", make_controller(config["residual_base"], config["residual_base_params"], mode="velocity")),
                   ("residual_sac", residual)]
    rng = np.random.default_rng(9999)
    scenarios = {"heldout": [sample_plant(rng) for _ in range(4)],
                 "payload_2kg": [PlantParams(extra_payload_kg=OOD_PAYLOAD_KG)]}
    refs = {speed: TASKS[task](speed=speed) for speed in SPEEDS}
    lever = 0.1 if cost == "pose" else 0.0
    rows = []
    for identifier, controller in controllers:
        for scenario, plants in scenarios.items():
            for speed, ref in refs.items():
                for plant_index, plant in enumerate(plants):
                    rollout = UREnv(plant=plant, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD,
                                    seed=plant_index).run(controller, ref, ori_lever_m=lever)
                    acc = getattr(rollout, "servo_acc_limited", None)
                    rows.append(clean(dict(case_id=identifier, controller=controller.name, task=task, cost=cost,
                                seed=seed, scenario=scenario, plant_index=plant_index, speed=speed,
                                mode="velocity", rate_hz=rollout.rate_hz,
                                episode_cost=episode_cost(rollout, ori_lever_m=lever),
                                ppo_episode_cost=ppo_episode_cost(rollout, 1000.0, ori_lever_m=lever),
                                servo_acc_limit_pct=100 * float(np.mean(acc)) if acc is not None else None,
                                **tracking_metrics(rollout))))
        print(f"Evaluated {identifier}: 16 held-out and 4 payload-OOD episodes", flush=True)
    if len(rows) != 40:
        raise RuntimeError("incomplete paired benchmark")
    result = summarize(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out_dir / "summary.json", result)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    write(out_dir / "evaluation.json", dict(
        benchmark_root=relative(benchmark_root), benchmark_commit=checkout_commit(benchmark_root),
        cost_protocol=COST_PROTOCOL, constraint_protocol=CONSTRAINT_PROTOCOL, mode="velocity",
        heldout_seed=9999, noise_seed_offset=0, sensor_noise_std=MEASURED_JOINT_NOISE_STD,
        speeds=SPEEDS, episodes_per_controller=20,
        policy_sha256=residual.checkpoint_info["policy_sha256"],
        vecnorm_sha256=residual.checkpoint_info["vecnorm_sha256"],
        selected_transitions=residual.checkpoint_info["timesteps"], reward=config["reward_mode"],
        residual_base=config["residual_base"], residual_base_params=config["residual_base_params"],
        base_selection=config["residual_base_selection"], actor_rate_hz=50, base_rate_hz=500,
        source_sha256={p.relative_to(benchmark_root).as_posix(): sha(p)
                       for p in sorted((benchmark_root / "ur7e_bench").rglob("*.py"))},
        selection=config["selection"], learning_returns_comparable=False,
        scenarios="4 held-out draws and an otherwise-default +2 kg OOD plant; identical for both controllers"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True, help="reward root containing <task>_<cost>_seedN/")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("figure8", "wrist"), default="figure8")
    parser.add_argument("--cost", choices=("position", "pose"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--benchmark-root", type=Path, help="optional pinned integration checkout (fresh process)")
    args = parser.parse_args()
    score(args.models_dir, args.out_dir, seed=args.seed, task=args.task, cost=args.cost,
          benchmark_root=args.benchmark_root)


if __name__ == "__main__":
    main()
