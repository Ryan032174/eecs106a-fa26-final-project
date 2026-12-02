"""Evaluate residual PPO and its recorded base through the official benchmark harness."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppo.train import write_json
from residual_ppo.train import BENCHMARK_PROFILE
from ur7e_bench.constraints import CONSTRAINT_PROTOCOL
from ur7e_bench.metrics import COST_PROTOCOL


def evaluation_descriptor(pair):
    """Describe the actual embedded base; never relabel the old frozen gains."""
    config = pair["config"]
    expected = dict(algorithm="PPO", benchmark_profile=BENCHMARK_PROFILE, mode="velocity",
                    cost_protocol=COST_PROTOCOL, constraint_protocol=CONSTRAINT_PROTOCOL,
                    policy_interface="v1", rate_hz=50.0, base_rate_hz=500.0)
    if any(config.get(key) != value for key, value in expected.items()) or not config.get("residual_base"):
        raise ValueError("checkpoint is not a current residual PPO benchmark experiment")
    return dict(task=config["task"], cost=config["cost"], mode="velocity", cost_protocol=COST_PROTOCOL,
                constraint_protocol=CONSTRAINT_PROTOCOL,
                constraint_penalty_weight=config["constraint_penalty_weight"],
                controllers={config["residual_base"]: [dict(seed=config["seed"],
                                best_params=config["residual_base_params"])]},
                base_selection=config["residual_base_selection"],
                configuration_source="residual checkpoint's actual embedded base parameters",
                policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"])


def summarize(rows):
    groups = dict.fromkeys((row["scenario"], row["controller"], float(row["speed"])) for row in rows)
    summary = []
    for scenario, controller, speed in groups:
        group = [row for row in rows if (row["scenario"], row["controller"], float(row["speed"]))
                 == (scenario, controller, speed)]
        failures = sum(row["failed"].lower() in ("true", "1") for row in group)
        mean = lambda key: statistics.mean(float(row[key]) for row in group)
        summary.append(dict(scenario=scenario, controller=controller, speed=speed, episodes=len(group),
                            failures=failures, ee_rmse_mm=None if failures else mean("ee_rmse_mm"),
                            ori_rms_deg=None if failures else mean("ori_rms_deg"),
                            ppo_episode_cost=mean("ppo_episode_cost"),
                            speed_violations=sum(int(row["speed_constraint_count"]) for row in group),
                            acceleration_violations=sum(int(row["acceleration_constraint_count"]) for row in group)))
    return summary


def score(models_dir, out_dir, seed=0):
    models_dir, out_dir = Path(models_dir).resolve(), Path(out_dir).resolve()
    prefix = models_dir / f"ppo_seed{seed}"
    pair = json.loads(prefix.with_name(prefix.name + "_checkpoint.json").read_text(encoding="utf-8"))
    config = pair["config"]
    descriptor = evaluation_descriptor(pair)
    if config["seed"] != seed:
        raise ValueError("checkpoint seed does not match the requested evaluation")
    for path, key in ((prefix.with_suffix(".zip"), "policy_sha256"),
                      (prefix.with_name(prefix.name + "_vecnorm.pkl"), "vecnorm_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pair[key]:
            raise ValueError(f"checkpoint/statistics checksum mismatch: {path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # The public evaluator derives artifact suffixes from the descriptor filename.
    suffix = f"_{config['task']}_{config['cost']}_{config['reward_mode']}_residual_seed{seed}"
    descriptor_path = out_dir / f"tuned_gains_velocity_dr{suffix}.json"
    write_json(descriptor_path, descriptor)
    command = [sys.executable, "-B", "scripts/evaluate_velocity.py", "--mode", "velocity",
               "--task", config["task"], "--cost", config["cost"], "--gains", str(descriptor_path),
               "--residual", str(seed), "--residual-dir", str(models_dir), "--out-dir", str(out_dir)]
    with (out_dir / "evaluation.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out_dir / f"metrics_velocity{suffix}.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for name in (config["residual_base"], "PPO residual"):
        if sum(row["controller"] == name for row in rows) != 20:
            raise RuntimeError(f"expected 16 held-out and 4 +2 kg episodes for {name}")
    if len(rows) != 40:
        raise RuntimeError("unexpected benchmark evaluation episode count")
    summary = summarize(rows)
    write_json(out_dir / "summary.json", summary)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_json(out_dir / "checkpoint_provenance.json",
               dict(selected_step=pair["timesteps"], policy_sha256=pair["policy_sha256"],
                    normalization_sha256=pair["vecnorm_sha256"], reward=config["reward_mode"],
                    reward_profile=config["training_reward_profile"],
                    base_selection=config["residual_base_selection"],
                    base_params=config["residual_base_params"], source_sha256=config["source_sha256"],
                    selection=config["selection"], command=command))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(score(args.models_dir, args.out_dir, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
