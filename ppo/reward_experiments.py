"""Track and run the two single-seed wrist/pose PPO reward experiments sequentially.

The current figure-eight pilot finishes first. Each wrist reward receives the
same one-million-step budget and is scored by scripts/evaluate_velocity.py.
No frozen results are replaced and no additional seeds or SAC runs are started.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo.benchmark import now, protocol_sources, sha, write_json

QUEUE = ROOT / "ppo/logs/wrist_reward_comparison"
REPORTS = ROOT / "ppo/reports/wrist_reward_comparison"
PRIOR = ROOT / "ppo/logs/tracking_figure8_position_1m_seed0/status.json"
GAINS = "results/tuned_gains_velocity_dr_wrist_pose.json"


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def make_plan(root=ROOT):
    jobs = [dict(name=f"wrist_pose_{reward}_1m_seed0", task="wrist", cost="pose", reward=reward,
                 seed=0, steps=1_000_000, envs=4,
                 model_dir=f"ppo/models/wrist_pose_{reward}_1m_seed0",
                 tensorboard_dir=f"ppo/logs/wrist_reward_comparison/tensorboard/{reward}",
                 report_dir=f"ppo/reports/wrist_reward_comparison/{reward}")
            for reward in ("shaped", "tracking_shared_cost")]
    return dict(created_at_utc=now(), algorithm="PPO", ppo_profile="standard", interface="v1",
                jobs=jobs, total_transitions=2_000_000, concurrency=1,
                wait_for="ppo/logs/tracking_figure8_position_1m_seed0/status.json",
                source_sha256=protocol_sources(root), gains_sha256={GAINS: sha(root / GAINS)},
                selection="fewest validation failures, then exact ppo_episode_cost",
                compare_metrics=["validation/ee_rmse_mm", "validation/ori_rms_deg", "validation/failures", "validation/ppo_episode_cost"],
                raw_training_returns_comparable=False,
                evaluation="scripts/evaluate_velocity.py; one seed; 16 held-out + 4 OOD episodes per model",
                automatic_seed_expansion=False)


def verify(plan, root=ROOT):
    for relative, expected in {**plan["source_sha256"], **plan["gains_sha256"]}.items():
        path = root / relative
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError(f"Pinned source or gains changed: {relative}")


def training_command(job, root=ROOT):
    return [sys.executable, "-B", "ppo/train.py", "--task", job["task"], "--cost", job["cost"],
            "--reward", job["reward"], "--ppo-profile", "standard", "--interface", "v1",
            "--seed", str(job["seed"]), "--steps", str(job["steps"]), "--envs", str(job["envs"]),
            "--rollout-steps", "1000", "--batch-size", "1000",
            "--out-dir", str(root / job["model_dir"]), "--tensorboard-dir", str(root / job["tensorboard_dir"])]


def manifest_path(job, root=ROOT):
    return root / job["model_dir"] / f"ppo_seed{job['seed']}_manifest.json"


def completed(job, root=ROOT, sources=None):
    manifest = read_json(manifest_path(job, root))
    if not manifest or manifest["status"] != "complete":
        return False
    config = manifest["config"]
    expected = dict(task=job["task"], cost=job["cost"], reward_mode=job["reward"], seed=job["seed"],
                    requested_transitions=job["steps"], policy_interface="v1", residual_base=None,
                    ppo_profile="standard")
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Existing model does not match the planned experiment: {job['name']}")
    if manifest["budget"]["transitions"] != job["steps"]:
        raise RuntimeError(f"Existing model has the wrong actual budget: {job['name']}")
    if sources and any(config.get("source_sha256", {}).get(key) != value for key, value in sources.items()):
        raise RuntimeError(f"Existing model has different training sources: {job['name']}")
    return True


def summarize(rows):
    result = []
    for scenario, speed in dict.fromkeys((r["scenario"], float(r["speed"])) for r in rows):
        group = [r for r in rows if r["scenario"] == scenario and float(r["speed"]) == speed]
        failures = sum(r["failed"].lower() in ("true", "1") for r in group)
        objective = statistics.mean(float(r["ppo_episode_cost"]) for r in group)
        result.append(dict(scenario=scenario, speed=speed, episodes=len(group), failures=failures,
                           ee_rmse_mm=None if failures else statistics.mean(float(r["ee_rmse_mm"]) for r in group),
                           ori_rms_deg=None if failures else statistics.mean(float(r["ori_rms_deg"]) for r in group),
                           exact_objective=objective if math.isfinite(objective) else None,
                           speed_violations=sum(int(r["speed_constraint_count"]) for r in group),
                           acceleration_violations=sum(int(r["acceleration_constraint_count"]) for r in group)))
    return result


def refresh_registry(plan, state):
    entries = []
    # Include both figure-eight runs so the experiment ledger spans both tasks.
    previous = [("figure8_position_shaped_seed0", "ppo/models/frozen/figure8_position", "shaped"),
                ("figure8_position_tracking_seed0", "ppo/models/tracking_figure8_position_1m_seed0", "tracking")]
    records = [dict(name=name, model_dir=path, reward=reward, task="figure8", cost="position", seed=0)
               for name, path, reward in previous]
    records += plan["jobs"]
    statuses = {j["name"]: j["status"] for j in state["jobs"]}
    for job in records:
        model_dir = ROOT / job["model_dir"]
        manifest = read_json(model_dir / "ppo_seed0_manifest.json") or {}
        config = manifest.get("config", {})
        progress = model_dir / "ppo_seed0_log/progress.csv"
        transitions = manifest.get("budget", {}).get("transitions", 0)
        if progress.exists():
            with progress.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    value = row.get("time/total_timesteps")
                    if value:
                        transitions = max(transitions, int(float(value)))
        entry = dict(experiment=job["name"], task=job["task"], cost=job["cost"], seed=job["seed"],
                     reward=job["reward"], status=statuses.get(job["name"], manifest.get("status", "queued")),
                     requested_steps=config.get("requested_transitions", job.get("steps")),
                     actual_steps=transitions, model_dir=job["model_dir"], best=manifest.get("best"),
                     validation_csv=str((model_dir / "ppo_seed0_validation.csv").relative_to(ROOT)),
                     training_git_commit=config.get("git_commit"), started_at_utc=config.get("started_at_utc"),
                     wall_s=manifest.get("budget", {}).get("wall_s"))
        pair = read_json(model_dir / "ppo_seed0_checkpoint.json")
        if pair:
            entry.update(selected_step=pair["timesteps"], policy_sha256=pair["policy_sha256"],
                         normalization_sha256=pair["vecnorm_sha256"])
        entries.append(entry)
    write_json(REPORTS / "registry.json", dict(updated_at_utc=now(), queue_status=state["status"], experiments=entries))
    columns = ["experiment", "task", "cost", "seed", "reward", "status", "requested_steps", "actual_steps", "selected_step", "model_dir"]
    with (REPORTS / "experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)


def write_comparison(plan):
    rows = []
    for job in plan["jobs"]:
        for row in read_json(ROOT / job["report_dir"] / "summary.json") or []:
            rows.append(dict(reward=job["reward"], seed=job["seed"], **row))
    if rows:
        with (REPORTS / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(REPORTS / "comparison.json", dict(task="wrist", cost="pose", seeds=[0],
               steps_per_model=1_000_000, selection=plan["selection"], results=rows,
               raw_training_returns_comparable=False,
               interpretation="Single-seed reward ablation; failed prefixes are not successful tracking scores."))


def seed_tensorboard_metadata(plan):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.compat.proto.types_pb2 import DT_STRING
    from tensorboard.plugins.text.metadata import create_summary_metadata
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    for job in plan["jobs"]:
        writer = EventFileWriter(str(ROOT / job["tensorboard_dir"] / "ppo_seed0"))
        try:
            value = Summary.Value(tag="experiment/configuration", metadata=create_summary_metadata(display_name="Experiment settings", description="Scheduled experiment settings"),
                                  tensor=TensorProto(dtype=DT_STRING, string_val=[json.dumps(job, indent=2).encode()]))
            writer.add_event(Event(wall_time=time.time(), step=0, summary=Summary(value=[value])))
            writer.flush()
        finally:
            writer.close()


def audit_references():
    from ur7e_bench.randomization import TRAIN_SPEEDS
    from ur7e_bench.references import TASKS
    from ur7e_bench.model import VELOCITY_LIMITS
    import numpy as np
    rows = []
    for speed in sorted(set(TRAIN_SPEEDS) | {.25, .5, .75, 1.0}):
        ref = TASKS["wrist"](speed=speed)
        peak = np.max(np.abs(ref.qd), axis=0)
        rows.append(dict(speed=speed, duration_s=float(ref.duration), peak_joint_velocity_rad_s=peak.tolist(),
                         velocity_limit_ratio=float(np.max(peak / VELOCITY_LIMITS)),
                         raw_joint_reference_infeasible=bool(np.any(peak > VELOCITY_LIMITS))))
    write_json(REPORTS / "reference_feasibility.json", dict(task="wrist", cost="pose", ori_lever_m=.1,
               raw_joint_reference_bonus=False, samples=rows,
               note="The original reference and limits are unchanged. Both rewards face the same infeasibility."))


def evaluate(job, update):
    original = ROOT / GAINS
    gains = read_json(original)
    gains["controllers"] = {}
    gains["note"] = "Single-seed PPO reward comparison; original frozen gains/results are preserved."
    descriptor = QUEUE / f"tuned_gains_velocity_dr_wrist_pose_{job['reward']}_seed0.json"
    write_json(descriptor, gains)
    out = ROOT / job["report_dir"]
    command = [sys.executable, "-B", "scripts/evaluate_velocity.py", "--task", "wrist", "--cost", "pose",
               "--gains", str(descriptor), "--ppo", "0", "--ppo-dir", str(ROOT / job["model_dir"]),
               "--out-dir", str(out)]
    with (QUEUE / f"evaluate_{job['reward']}.log").open("w") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while child.poll() is None:
            update("evaluating")
            time.sleep(10)
        if child.returncode:
            raise RuntimeError(f"Evaluation failed for {job['name']}; inspect its evaluation log")
    with (out / f"metrics_velocity_wrist_pose_{job['reward']}_seed0.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 20 or any(r["controller"] != "PPO" for r in rows):
        raise RuntimeError("Expected exactly 20 PPO-only evaluation episodes")
    write_json(out / "summary.json", summarize(rows))
    pair = read_json(ROOT / job["model_dir"] / "ppo_seed0_checkpoint.json")
    write_json(out / "checkpoint_provenance.json", dict(selected_step=pair["timesteps"],
               policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"],
               reward=job["reward"], source_sha256=pair["config"]["source_sha256"]))


def run(plan):
    import fcntl
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Wrist reward comparison already running; no duplicate started.", flush=True)
            return
        verify(plan)
        old = read_json(QUEUE / "status.json")
        state = old or dict(jobs=[dict(**j, status="queued") for j in plan["jobs"]])
        state.update(pid=os.getpid(), source_sha256=plan["source_sha256"])

        def update(status, **values):
            state.update(status=status, updated_at_utc=now(), **values)
            write_json(QUEUE / "status.json", state)
            refresh_registry(plan, state)

        try:
            update("waiting_for_figure8")
            seed_tensorboard_metadata(plan)
            while True:
                prior = read_json(PRIOR)
                if prior and prior["status"] in ("complete_single_run", "needs_attention", "superseded"):
                    break
                if prior is None:
                    raise RuntimeError("Cannot locate current figure-eight pilot status")
                update("waiting_for_figure8", dependency_status=prior["status"])
                time.sleep(30)
            verify(plan)
            audit_references()
            for job, entry in zip(plan["jobs"], state["jobs"]):
                verify(plan)
                out = ROOT / job["report_dir"]
                if completed(job, sources=plan["source_sha256"]):
                    entry["status"] = "trained"
                else:
                    if manifest_path(job).exists():
                        raise RuntimeError(f"Partial model exists for {job['name']}; inspect before restarting")
                    command = training_command(job)
                    with (QUEUE / f"train_{job['reward']}.log").open("w") as log:
                        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                 start_new_session=True)
                        entry.update(status="training", started_at_utc=now(), training_pid=child.pid, command=command)
                        while child.poll() is None:
                            update("training", current_job=job["name"])
                            time.sleep(30)
                        if child.returncode:
                            raise RuntimeError(f"Training failed for {job['name']}; inspect its training log")
                    verify(plan)
                    if not completed(job, sources=plan["source_sha256"]):
                        raise RuntimeError("Trainer did not complete the exact planned budget")
                    entry.update(status="trained", training_finished_at_utc=now())
                if not (out / "summary.json").exists():
                    entry["status"] = "evaluating"
                    update("evaluating", current_job=job["name"])
                    evaluate(job, update)
                    verify(plan)
                entry.update(status="complete", finished_at_utc=now())
                write_comparison(plan)
                update("between_jobs")
            update("complete", finished_at_utc=now(), comparison=str(REPORTS / "comparison.csv"))
        except BaseException as error:
            update("needs_attention", error=f"{type(error).__name__}: {error}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "status", "audit"))
    args = parser.parse_args()
    if args.command == "audit":
        audit_references()
        print(json.dumps(read_json(REPORTS / "reference_feasibility.json"), indent=2))
        return
    if args.command == "status":
        print(json.dumps(read_json(QUEUE / "status.json"), indent=2))
        return
    path = QUEUE / "plan.json"
    plan = read_json(path)
    if plan is None:
        plan = make_plan()
        write_json(path, plan)
        write_json(REPORTS / "run_plan.json", plan)
    if args.command == "plan":
        state = read_json(QUEUE / "status.json") or dict(status="planned", jobs=[dict(**job, status="queued") for job in plan["jobs"]])
        refresh_registry(plan, state)
        print(json.dumps({k: v for k, v in plan.items() if k not in ("source_sha256", "gains_sha256")}, indent=2))
    else:
        run(plan)


if __name__ == "__main__":
    main()
