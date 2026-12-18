"""Sequential SAC reward comparison: two tasks, two rewards, one seed, 1M steps each."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sac.benchmark import now, protocol_sources, sha, write_json
from ppo.reward_experiments import read_json, summarize
from ur7e_bench.metrics import COST_PROTOCOL

QUEUE = ROOT / "sac/logs/reward_comparison_fast_1m_seed0"
MODELS = ROOT / "sac/models/reward_comparison_fast_1m_seed0"
REPORTS = ROOT / "sac/reports/reward_comparison_fast_1m_seed0"


def make_plan(root=ROOT):
    jobs = []
    for task, cost in (("figure8", "position"), ("wrist", "pose")):
        for reward in ("shaped", "tracking_shared_cost"):
            name = f"{task}_{cost}_{reward}_1m_seed0"
            jobs.append(dict(name=name, task=task, cost=cost, reward=reward, seed=0, steps=1_000_000,
                             envs=1, sac_profile="fast", train_freq=4, gradient_steps=1,
                             models_dir=f"sac/models/reward_comparison_fast_1m_seed0/{reward}",
                             run_dir=f"sac/models/reward_comparison_fast_1m_seed0/{reward}/{task}_{cost}_seed0",
                             logs_dir=f"sac/logs/reward_comparison_fast_1m_seed0/{name}",
                             report_dir=f"sac/reports/reward_comparison_fast_1m_seed0/{name}"))
    sources = protocol_sources(root)
    for path in [*root.glob("ppo/*.py"), root / "requirements.txt", root / "requirements-ppo.txt",
                 root / "sac/requirements.txt"]:
        if path.exists():
            sources[str(path.relative_to(root)).replace("\\", "/")] = sha(path)
    return dict(created_at_utc=now(), algorithm="SAC", jobs=jobs, total_transitions=4_000_000,
                concurrency=1, minimum_available_gib=4., source_sha256=sources,
                interface="v1", control_hz=50., observation_dim=90, action_scale=.5,
                reward_definitions=dict(shaped="Unchanged shared shaped baseline",
                                        tracking_shared_cost="Optional shared-cost 20 mm / 3 mm reward"),
                evaluation="Official evaluate_velocity.py: 16 held-out + 4 OOD episodes per model",
                selection="Validation failures first, then exact ppo_episode_cost",
                raw_training_returns_comparable=False,
                note="Fast SAC: one environment, one gradient update per four transitions after warmup; no extra seeds")


def verify(plan, root=ROOT):
    for relative, expected in plan["source_sha256"].items():
        if not (root / relative).exists() or sha(root / relative) != expected:
            raise RuntimeError(f"Pinned source changed: {relative}")


def training_command(job, root=ROOT):
    return [sys.executable, "-B", "sac/train.py", "--task", job["task"], "--cost", job["cost"],
            "--reward", job["reward"], "--seed", str(job["seed"]), "--steps", str(job["steps"]),
            "--envs", str(job["envs"]), "--sac-profile", job["sac_profile"],
            "--train-freq", str(job["train_freq"]), "--gradient-steps", str(job["gradient_steps"]),
            "--models-dir", str(root / job["models_dir"]), "--logs-dir", str(root / job["logs_dir"])]


def manifest_path(job, root=ROOT):
    return root / job["run_dir"] / "sac_seed0_manifest.json"


def completed(job, root=ROOT, sources=None):
    manifest = read_json(manifest_path(job, root))
    if not manifest or manifest["status"] != "complete":
        return False
    config = manifest["config"]
    expected = dict(algorithm="SAC", task=job["task"], cost=job["cost"], reward_mode=job["reward"],
                    seed=0, requested_transitions=job["steps"], envs=1, policy_interface="v1", residual_base=None,
                    benchmark_profile="integration-shared-v1", constraint_penalty_weight=1000.,
                    sac_profile=job["sac_profile"])
    if any(config.get(k) != v for k, v in expected.items()) or manifest["budget"]["transitions"] != job["steps"]:
        raise RuntimeError(f"Completed SAC model does not match task/reward/budget: {job['name']}")
    if any(config.get('sac', {}).get(key) != job[key] for key in ('train_freq', 'gradient_steps')):
        raise RuntimeError(f"Completed SAC model used different update settings: {job['name']}")
    if sources and any(config.get("source_sha256", {}).get(k) != v for k, v in sources.items()):
        raise RuntimeError(f"Completed SAC model used different source: {job['name']}")
    return True


def evaluation_descriptor(pair):
    config = pair["config"]
    if config["algorithm"] != "SAC" or config["cost_protocol"] != COST_PROTOCOL:
        raise ValueError("Expected SAC using the current shared scoring protocol")
    return dict(task=config["task"], cost=config["cost"], mode="velocity", cost_protocol=COST_PROTOCOL,
                constraint_penalty_weight=config["constraint_penalty_weight"], controllers={},
                configuration_source="SAC checkpoint; no legacy classical gains reused",
                policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"])


def refresh(plan, state):
    rows = []
    for job, entry in zip(plan["jobs"], state["jobs"]):
        manifest = read_json(manifest_path(job)) or {}
        config = manifest.get("config", {})
        pair = read_json(ROOT / job["run_dir"] / "sac_seed0_checkpoint.json") or {}
        steps = manifest.get("budget", {}).get("transitions", 0)
        progress = ROOT / job["logs_dir"] / f"{job['task']}_{job['cost']}_sac_seed0_log/progress.csv"
        if progress.exists():
            with progress.open(newline="") as handle:
                for record in csv.DictReader(handle):
                    if record.get("time/total_timesteps"):
                        steps = max(steps, int(float(record["time/total_timesteps"])))
        rows.append(dict(experiment=job["name"], algorithm="SAC", task=job["task"], cost=job["cost"],
                    reward=job["reward"], seed=0, status=entry["status"], requested_steps=job["steps"],
                    actual_steps=steps, model_dir=job["run_dir"], selected_step=pair.get("timesteps"),
                    best_validation=manifest.get("best"), sac_training=manifest.get("sac_training"),
                    policy_sha256=pair.get("policy_sha256"), normalization_sha256=pair.get("vecnorm_sha256"),
                    training_git_commit=config.get("git_commit"), started_at_utc=config.get("started_at_utc"),
                    wall_s=manifest.get("budget", {}).get("wall_s"),
                    evaluation=read_json(ROOT / job["report_dir"] / "summary.json")))
    write_json(REPORTS / "registry.json", dict(updated_at_utc=now(), status=state["status"], experiments=rows,
               raw_training_returns_comparable=False, note="Single-seed reward ablation, separate from frozen benchmark tables"))
    with (REPORTS / "experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["experiment", "algorithm", "task", "cost", "reward", "seed", "status", "requested_steps", "actual_steps", "selected_step", "model_dir"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    comparisons = [dict(task=r["task"], cost=r["cost"], reward=r["reward"], **s) for r in rows for s in r["evaluation"] or []]
    if comparisons:
        with (REPORTS / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)


def seed_tensorboard(plan):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.compat.proto.types_pb2 import DT_STRING
    from tensorboard.plugins.text.metadata import create_summary_metadata
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    for job in plan["jobs"]:
        path = ROOT / job["logs_dir"] / "tensorboard" / f"{job['task']}_{job['cost']}_seed0"
        writer = EventFileWriter(str(path))
        try:
            value = Summary.Value(tag="experiment/configuration", metadata=create_summary_metadata(
                      display_name="SAC experiment", description="Scheduled settings, not training metrics"),
                      tensor=TensorProto(dtype=DT_STRING, string_val=[json.dumps(job, indent=2).encode()]))
            writer.add_event(Event(wall_time=time.time(), step=0, summary=Summary(value=[value])))
            writer.flush()
        finally:
            writer.close()


def available_memory_gib():
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) / 1024**2


def active_trainers():
    result = []
    for directory in Path("/proc").iterdir():
        if directory.name.isdigit():
            try:
                args = (directory / "cmdline").read_bytes().split(b"\0")
                if len(args) > 2 and args[2] in (b"sac/train.py", b"ppo/train.py", b"ppo/train_reward_variant.py"):
                    result.append(int(directory.name))
            except (FileNotFoundError, PermissionError):
                pass
    return result


def evaluate(job, update):
    pair = read_json(ROOT / job["run_dir"] / "sac_seed0_checkpoint.json")
    out = ROOT / job["report_dir"]
    suffix = f"_{job['task']}_{job['cost']}_{job['reward']}_sac_seed0"
    descriptor = out / f"tuned_gains_velocity_dr{suffix}.json"
    write_json(descriptor, evaluation_descriptor(pair))
    command = [sys.executable, "-B", "scripts/evaluate_velocity.py", "--task", job["task"], "--cost", job["cost"],
               "--gains", str(descriptor), "--sac", "0", "--sac-dir", str(ROOT / job["models_dir"]), "--out-dir", str(out)]
    with (out / "evaluation.log").open("w") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while child.poll() is None:
            update("evaluating")
            time.sleep(10)
        if child.returncode:
            raise RuntimeError(f"Evaluation failed for {job['name']}")
    with (out / f"metrics_velocity{suffix}.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 20 or any(r["controller"] != "SAC" for r in rows):
        raise RuntimeError("Expected exactly 20 SAC-only evaluation episodes")
    write_json(out / "summary.json", summarize(rows))
    write_json(out / "checkpoint_provenance.json", dict(selected_step=pair["timesteps"],
               policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"],
               reward=pair["config"]["reward_mode"], source_sha256=pair["config"]["source_sha256"]))


def run(plan):
    import fcntl
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("SAC comparison already running; no duplicate started.", flush=True)
            return
        verify(plan)
        state = read_json(QUEUE / "status.json") or dict(jobs=[dict(**j, status="queued") for j in plan["jobs"]])
        state.update(pid=os.getpid())

        def update(status, **values):
            state.update(status=status, updated_at_utc=now(), **values)
            write_json(QUEUE / "status.json", state)
            refresh(plan, state)

        try:
            update("starting")
            seed_tensorboard(plan)
            for job, entry in zip(plan["jobs"], state["jobs"]):
                verify(plan)
                if not completed(job, sources=plan["source_sha256"]):
                    if manifest_path(job).exists():
                        raise RuntimeError(f"Partial SAC model exists; preserve it before any retry: {job['name']}")
                    while active_trainers() or available_memory_gib() < plan["minimum_available_gib"]:
                        update("waiting_for_resources", available_gib=available_memory_gib(), other_training_pids=active_trainers())
                        time.sleep(30)
                    command = training_command(job)
                    with (QUEUE / f"train_{job['name']}.log").open("w") as log:
                        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        entry.update(status="training", training_pid=child.pid, started_at_utc=now(), command=command)
                        while child.poll() is None:
                            update("training", current_job=job["name"], available_gib=available_memory_gib())
                            time.sleep(30)
                        if child.returncode:
                            raise RuntimeError(f"SAC training failed: {job['name']}; inspect its log")
                    verify(plan)
                    if not completed(job, sources=plan["source_sha256"]):
                        raise RuntimeError("SAC did not complete its exact planned budget")
                entry["status"] = "evaluating"
                update("evaluating", current_job=job["name"])
                if not (ROOT / job["report_dir"] / "summary.json").exists():
                    evaluate(job, update)
                    verify(plan)
                entry.update(status="complete", finished_at_utc=now())
                update("between_jobs")
            update("complete", finished_at_utc=now())
        except BaseException as error:
            update("needs_attention", error=f"{type(error).__name__}: {error}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "status"))
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps(read_json(QUEUE / "status.json"), indent=2))
        return
    plan = read_json(QUEUE / "plan.json")
    if plan is None:
        plan = make_plan()
        write_json(QUEUE / "plan.json", plan)
        write_json(REPORTS / "run_plan.json", plan)
    if args.command == "plan":
        state = read_json(QUEUE / "status.json") or dict(status="planned", jobs=[dict(**j, status="queued") for j in plan["jobs"]])
        refresh(plan, state)
        print(json.dumps({k: v for k, v in plan.items() if k != "source_sha256"}, indent=2))
    else:
        run(plan)


if __name__ == "__main__":
    main()
