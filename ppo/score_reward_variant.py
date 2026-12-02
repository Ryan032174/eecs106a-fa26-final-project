"""Score one PPO checkpoint using model-derived metadata and the official evaluator.

No old classical gains are relabelled: the descriptor contains only the PPO's
actual task, objective protocol, constraint weight and an empty controller set.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo.benchmark import write_json
from ppo.reward_experiments import summarize
from ur7e_bench.metrics import COST_PROTOCOL


def evaluation_descriptor(pair):
    config = pair["config"]
    if config["cost_protocol"] != COST_PROTOCOL:
        raise ValueError("Checkpoint does not use the current exact benchmark cost")
    if config.get("residual_base") is not None or config["mode"] != "velocity":
        raise ValueError("This evaluator is for standalone velocity PPO")
    return dict(task=config["task"], cost=config["cost"], mode="velocity", cost_protocol=COST_PROTOCOL,
                constraint_penalty_weight=config["constraint_penalty_weight"], controllers={},
                configuration_source="PPO checkpoint; no classical gain file reused",
                policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"])


def score(models, out, tag, seed=0):
    models, out = Path(models), Path(out)
    pair = json.loads((models / f"ppo_seed{seed}_checkpoint.json").read_text())
    descriptor = evaluation_descriptor(pair)
    task, cost = descriptor["task"], descriptor["cost"]
    suffix = f"_{task}_{cost}_{tag}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    gains = out / f"tuned_gains_velocity_dr{suffix}.json"
    write_json(gains, descriptor)
    command = [sys.executable, "-B", "scripts/evaluate_velocity.py", "--task", task, "--cost", cost,
               "--gains", str(gains), "--ppo", str(seed), "--ppo-dir", str(models), "--out-dir", str(out)]
    with (out / "evaluation.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out / f"metrics_velocity{suffix}.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 20 or any(r["controller"] != "PPO" for r in rows):
        raise RuntimeError("Expected exactly 20 PPO-only evaluation episodes")
    summary = summarize(rows)
    write_json(out / "summary.json", summary)
    write_json(out / "checkpoint_provenance.json", dict(selected_step=pair["timesteps"],
               policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"],
               reward=pair["config"]["reward_mode"], source_sha256=pair["config"]["source_sha256"],
               evaluation_configuration_source=descriptor["configuration_source"]))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(score(args.models_dir, args.out_dir, args.tag, args.seed), indent=2))
