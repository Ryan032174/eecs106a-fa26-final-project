"""Score saved RL policies and integration baselines on identical benchmark episodes."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SPEEDS = (0.25, 0.5, 0.75, 1.0)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(value):
    """Keep JSON standard; infinity means an unsuccessful benchmark episode."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkout_commit(path):
    gitdir = Path(path) / ".git"
    if gitdir.is_file():
        target = gitdir.read_text().strip().removeprefix("gitdir: ")
        # A worktree made by Windows Git is also usable from the WSL runtime.
        if os.name != "nt" and len(target) > 2 and target[1:3] == ":/":
            target = f"/mnt/{target[0].lower()}/{target[3:]}"
        gitdir = (Path(path) / target).resolve()
    return subprocess.check_output(["git", f"--git-dir={gitdir}", "rev-parse", "HEAD"], text=True).strip()


def runtime_versions():
    return dict(python=sys.version.split()[0], platform=sys.platform, torch_threads=1,
                packages={name: importlib.metadata.version(name)
                          for name in ("mujoco", "numpy", "torch", "stable-baselines3")})


def result_cache(rollouts_dir, description):
    """Bind progress and replay files to the exact checkpoint set and evaluation protocol."""
    payload = json.dumps(clean(description), sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return Path(rollouts_dir) / digest


def include_residual_bases(cases):
    """Add an exact ablation if a residual's embedded gains differ from the frozen baselines."""
    for case in tuple(cases):
        config = case.get("config", {})
        if case["kind"] != "policy" or not config.get("residual_base"):
            continue
        same = lambda base: (base["kind"] == "classical" and base["task"] == case["task"]
            and base["cost"] == case["cost"] and base["params"] == config["residual_base_params"]
            and base.get("controller_name", base["label"]) == config["residual_base"])
        if not any(same(base) for base in cases):
            cases.append(dict(id=case["id"] + "__embedded_base", label="Embedded base: " + case["label"],
                              controller_name=config["residual_base"], family="Classical", kind="classical",
                              task=case["task"], cost=case["cost"], seed=case["seed"],
                              params=dict(config["residual_base_params"]), experimental=False,
                              constraint_penalty_weight=config["constraint_penalty_weight"]))


def activate_benchmark(path):
    """Import only the selected checkout, never a mixture of two branch versions."""
    path = Path(path).resolve()
    for name in ("ur7e_bench", "sac", "ppo"):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(path):
            raise RuntimeError(f"{name} already imported from another checkout; use a fresh process")
    if not (path / "scripts/evaluate_velocity.py").exists():
        raise ValueError("--benchmark-root must contain integration's evaluation harness")
    sys.path.insert(0, str(path))
    return path


def policy_case(directory, algorithm, *, published=None, experimental=False):
    directory = Path(directory)
    stem = "sac_seed0" if algorithm == "SAC" else "ppo_seed0"
    pair = read(directory / f"{stem}_checkpoint.json")
    manifest = read(directory / f"{stem}_manifest.json")
    config = pair["config"]
    for filename, key in ((f"{stem}.zip", "policy_sha256"), (f"{stem}_vecnorm.pkl", "vecnorm_sha256")):
        if sha(directory / filename) != pair[key]:
            raise ValueError(f"checkpoint pair mismatch: {directory / filename}")
    residual = bool(config.get("residual_base"))
    family = f"Residual {algorithm}" if residual else algorithm
    reward = config.get("reward_mode", config.get("reward_profile", "shaped"))
    task, cost = config["task"], config["cost"]
    identifier = f"{task}_{cost}__{family.lower().replace(' ', '_')}__{reward}"
    budget = manifest.get("budget", {})
    return dict(id=identifier, label=f"{family} / {reward}", family=family, kind="policy",
                task=task, cost=cost, directory=relative(directory), experimental=experimental,
                seed=config["seed"], selected_transitions=pair["timesteps"],
                requested_transitions=config.get("requested_transitions", (published or {}).get("requested_transitions")),
                recorded_transitions=budget.get("transitions", (published or {}).get("recorded_transitions")),
                training_status=manifest["status"], validation=manifest.get("best", {}),
                policy_sha256=pair["policy_sha256"], vecnorm_sha256=pair["vecnorm_sha256"],
                training_git_commit=config.get("git_commit"), source_sha256=config.get("source_sha256"),
                training_wall_s=budget.get("training_wall_s"), config=config,
                published=published is not None)


def inventory(benchmark_root, residual_models, residual_sac_models=None):
    catalog = read(ROOT / "trained_models/catalog.json")
    cases, skipped = [], []
    for entry in catalog["models"]:
        directory = ROOT / "trained_models" / entry["directory"]
        # The 200k public snapshot is superseded by its completed 1M run.
        if entry["algorithm"] == "Residual PPO" and entry["task"] == "figure8":
            skipped.append(dict(**entry, reason="superseded by completed local 1M run"))
            continue
        case = policy_case(directory, "SAC" if entry["algorithm"] in ("SAC", "Residual SAC") else "PPO",
                           published=entry, experimental=entry.get("experimental", False))
        if case["family"] == "Residual PPO" and case["task"] == "figure8":
            skipped.append(dict(**entry, reason="superseded by completed local 1M run"))
            continue
        cases.append(case)
    for task, cost in (("figure8", "position"), ("wrist", "pose")):
        for reward in ("shaped", "tracking"):
            directory = Path(residual_models) / f"{task}_{cost}_{reward}"
            case = policy_case(directory, "PPO")
            if case["training_status"] != "complete" or case["recorded_transitions"] != 1_000_000:
                raise ValueError(f"expected completed 1M residual run: {directory}")
            cases.append(case)
    if residual_sac_models is not None:
        for task, cost in (("figure8", "position"), ("wrist", "pose")):
            for reward in ("shaped", "tracking"):
                directory = Path(residual_sac_models) / reward / f"{task}_{cost}_seed0"
                case = policy_case(directory, "SAC")
                if (case["family"] != "Residual SAC" or case["training_status"] != "complete"
                        or case["recorded_transitions"] != 1_000_000):
                    raise ValueError(f"expected completed 1M residual SAC run: {directory}")
                cases.append(case)
    for task, cost, filename in (("figure8", "position", "tuned_gains_velocity_dr.json"),
                                 ("wrist", "pose", "tuned_gains_velocity_dr_wrist_pose.json")):
        path = benchmark_root / "results" / filename
        gains = read(path)
        for index, (name, runs) in enumerate(gains["controllers"].items()):
            params = next(run["best_params"] for run in runs if run["seed"] == 0)
            cases.append(dict(id=f"{task}_{cost}__classical_{index}", label=name, family="Classical",
                              kind="classical", task=task, cost=cost, seed=0, params=params,
                              experimental=False, gains_file=relative(path), gains_sha256=sha(path),
                              constraint_penalty_weight=gains["constraint_penalty_weight"]))
    # Score the exact circle residual's fixed base, rather than borrowing gains tuned for figure8.
    circle = next(c for c in cases if c["family"] == "Residual PPO" and c["task"] == "circle")
    cases.append(dict(id="circle_position__embedded_base", label="Embedded circle base (fixed gains)",
                      family="Classical", kind="classical", task="circle", cost="position", seed=0,
                      params=circle["config"]["residual_base_params"], experimental=False,
                      controller_name=circle["config"]["residual_base"],
                      constraint_penalty_weight=circle["config"]["constraint_penalty_weight"]))
    include_residual_bases(cases)
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate model identifiers")
    return cases, skipped


def choose_demo(cases):
    """Select solely by saved validation, before looking at held-out results."""
    selected = []
    for family in ("PPO", "SAC", "Residual PPO"):
        candidates = [c for c in cases if c["family"] == family and c["task"] == "figure8"
                      and c.get("training_status") == "complete" and not c["experimental"]]
        selected.append(min(candidates, key=lambda c: (c["validation"]["failures"],
                                                       c["validation"]["ppo_episode_cost"]))["id"])
    return selected


def load_controller(case):
    from ur7e_bench.controllers.factory import make_controller
    if case["kind"] == "classical":
        return make_controller(case.get("controller_name", case["label"]), case["params"], mode="velocity")
    path = ROOT / case["directory"]
    if case["family"] == "Residual SAC":
        from residual_sac.controller import load_residual_sac
        return load_residual_sac(path.parent, seed=case["seed"], task=case["task"], cost=case["cost"])
    if case["family"] == "SAC":
        from sac.controller import load_sac
        return load_sac(path.parent, seed=case["seed"], task=case["task"], cost=case["cost"],
                        allow_experimental=case["experimental"])
    if case["experimental"]:
        from ppo.experimental_controller import load_ppo
    else:
        from ur7e_bench.controllers.learned import load_ppo
    return load_ppo(seed=case["seed"], results_dir=path, name=case["label"],
                    expected_task=case["task"], expected_cost=case["cost"])


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["case_id"], row["scenario"], row["speed"]), []).append(row)
    result = []
    for (case_id, scenario, speed), group in groups.items():
        failures = sum(r["failed"] for r in group)
        mean = lambda key: (None if any(r[key] is None for r in group)
                            else sum(r[key] for r in group) / len(group))
        summary = dict(case_id=case_id, scenario=scenario, speed=speed, episodes=len(group), failures=failures,
                       speed_violations=sum(r["speed_constraint_count"] for r in group),
                       acceleration_violations=sum(r["acceleration_constraint_count"] for r in group),
                       ppo_episode_cost=mean("ppo_episode_cost"), completion_frac=mean("completion_frac"))
        for key in ("ee_rmse_mm", "ori_rms_deg", "episode_cost", "effort_rms_nm", "smooth_rms_nm",
                    "saturation_frac", "compute_ms_median", "compute_ms_p99", "servo_acc_limit_pct"):
            summary[key] = None if failures else mean(key)
        summary["ee_peak_mm"] = None if failures else max(r["ee_peak_mm"] for r in group)
        result.append(summary)
    return result


def save_rollout(path, rollout):
    import numpy as np
    arrays = {f.name: value for f in dataclasses.fields(rollout)
              if isinstance(value := getattr(rollout, f.name), np.ndarray)}
    np.savez_compressed(path, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--residual-models", type=Path,
                        default=ROOT / "results/_tmp_residual_ppo_push/residual_ppo/models")
    parser.add_argument("--residual-sac-models", type=Path,
                        help="optional root containing completed shaped/ and tracking/ residual SAC runs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/rl_summary")
    parser.add_argument("--rollouts-dir", type=Path, default=ROOT / "results/_tmp_rl_summary_rollouts")
    parser.add_argument("--demo-speed", type=float, choices=SPEEDS, default=0.25)
    args = parser.parse_args()
    benchmark_root = activate_benchmark(args.benchmark_root)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from ur7e_bench.constraints import CONSTRAINT_PROTOCOL
    from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD
    from ur7e_bench.metrics import COST_PROTOCOL, tracking_metrics, episode_cost, ppo_episode_cost
    from ur7e_bench.model import PlantParams
    from ur7e_bench.randomization import sample_plant, OOD_PAYLOAD_KG
    from ur7e_bench.references import TASKS

    for path in (args.out_dir, args.rollouts_dir):
        path.mkdir(parents=True, exist_ok=True)
    cases, skipped = inventory(benchmark_root, args.residual_models, args.residual_sac_models)
    demo_ids = choose_demo(cases)
    rng = np.random.default_rng(9999)
    scenarios = {"heldout": [sample_plant(rng) for _ in range(4)],
                 "payload_2kg": [PlantParams(extra_payload_kg=OOD_PAYLOAD_KG)]}
    git_sha = checkout_commit(benchmark_root)
    source_files = sorted((benchmark_root / "ur7e_bench").rglob("*.py"))
    source_files += [benchmark_root / p for p in ("scripts/evaluate_velocity.py", "sac/controller.py",
                                                 "ppo/experimental_controller.py")]
    protocol = dict(benchmark_commit=git_sha, benchmark_root=relative(benchmark_root),
                    cost_protocol=COST_PROTOCOL, constraint_protocol=CONSTRAINT_PROTOCOL,
                    mode="velocity", stream_hz=500, physics_hz=1000, heldout_seed=9999,
                    noise_seed_offset=0, sensor_noise_std=MEASURED_JOINT_NOISE_STD, speeds=SPEEDS,
                    source_sha256={p.relative_to(benchmark_root).as_posix(): sha(p) for p in source_files},
                    plants={name: [dataclasses.asdict(p) for p in plants] for name, plants in scenarios.items()},
                    demo_ids=demo_ids, demo_speed=args.demo_speed,
                    selection="saved validation failures, then validation ppo_episode_cost; complete figure8 runs only",
                    episodes_per_case=20)
    protocol["runtime"] = runtime_versions()
    description = clean(dict(protocol=protocol, cases=cases, skipped=skipped))
    inventory_path = args.out_dir / "inventory.json"
    if inventory_path.exists() and read(inventory_path) != description:
        raise RuntimeError("output belongs to a different protocol/checkpoint set; choose a new --out-dir")
    write(inventory_path, description)
    cache_dir = result_cache(args.rollouts_dir, description)
    cache_dir.mkdir(parents=True, exist_ok=True)
    episode_path = cache_dir / "episodes.jsonl"
    rows = [json.loads(line) for line in episode_path.read_text().splitlines()] if episode_path.exists() else []
    done = {(r["case_id"], r["scenario"], r["speed"], r["plant_index"]) for r in rows}
    if len(done) != len(rows):
        raise RuntimeError("duplicate episodes in resume file")
    refs = {}
    demo = {"protocol": protocol, "rollouts_dir": relative(cache_dir), "models": []}
    started = time.perf_counter()
    for number, case in enumerate(cases, 1):
        print(f"[{number}/{len(cases)}] {case['id']}", flush=True)
        controller = None
        for scenario, plants in scenarios.items():
            for speed in SPEEDS:
                ref_key = (case["task"], speed)
                if ref_key not in refs:
                    refs[ref_key] = TASKS[case["task"]](speed=speed)
                ref = refs[ref_key]
                for plant_index, plant in enumerate(plants):
                    key = (case["id"], scenario, speed, plant_index)
                    is_demo = case["id"] in demo_ids and scenario == "heldout" and speed == args.demo_speed and plant_index == 0
                    rollout_path = cache_dir / f"{case['id']}.npz"
                    if key in done and (not is_demo or rollout_path.exists()):
                        continue
                    if controller is None:
                        controller = load_controller(case)
                    weight = case.get("config", {}).get("constraint_penalty_weight",
                                                        case.get("constraint_penalty_weight"))
                    if weight != 1000.0:
                        raise ValueError(f"unexpected constraint weight for {case['id']}")
                    env = UREnv(plant=plant, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=plant_index)
                    lever = 0.1 if case["cost"] == "pose" else 0.0
                    rollout = env.run(controller, ref, ori_lever_m=lever)
                    row = clean(dict(case_id=case["id"], scenario=scenario, speed=speed, plant_index=plant_index,
                                     rate_hz=rollout.rate_hz, reference_limit_ratio=getattr(ref, "limit_ratio", 0.0),
                                     episode_cost=episode_cost(rollout, ori_lever_m=lever),
                                     ppo_episode_cost=ppo_episode_cost(rollout, weight, ori_lever_m=lever),
                                     servo_acc_limit_pct=100 * np.mean(rollout.servo_acc_limited),
                                     solver_failures=getattr(controller, "fail_count", None),
                                     **tracking_metrics(rollout)))
                    if key not in done:
                        rows.append(row)
                        with episode_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(row, allow_nan=False) + "\n")
                        done.add(key)
                    if is_demo:
                        if rollout.failed:
                            raise RuntimeError(f"selected demo failed: {case['id']}: {rollout.failure_reason}")
                        save_rollout(rollout_path, rollout)
        print(f"  {len(rows)}/{20 * len(cases)} episodes; elapsed {time.perf_counter()-started:.1f}s", flush=True)
    for identifier in demo_ids:
        case = next(c for c in cases if c["id"] == identifier)
        row = next(r for r in rows if r["case_id"] == identifier and r["scenario"] == "heldout"
                   and r["speed"] == args.demo_speed and r["plant_index"] == 0)
        demo["models"].append(dict(id=identifier, label=case["family"], reward=case["config"]["reward_mode"],
                                   selected_transitions=case["selected_transitions"],
                                   rollout_sha256=sha(cache_dir / f"{identifier}.npz"),
                                   rollout=relative(cache_dir / f"{identifier}.npz"), metrics=row))
    if len(rows) != len(cases) * 20:
        raise RuntimeError("incomplete evaluation")
    write(args.out_dir / "summary.json", summarize(rows))
    write(args.out_dir / "demo.json", demo)
    with (args.out_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Complete: {len(rows)} episodes. Results: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
