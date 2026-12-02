"""Persistent, sequential SAC benchmark queue with frozen-source checks and scoring."""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import socket
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "sac/logs/frozen_benchmark"
MODELS = ROOT / "sac/models/frozen"
REPORTS = ROOT / "sac/reports/frozen"
CASES = (("figure8", "position"), ("wrist", "pose"))
SEEDS = (0, 1, 2)
PROFILE = "integration-shared-v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_sources(root):
    paths = [*root.glob("ur7e_bench/**/*.py"), *root.glob("models/**/*.xml"),
             *root.glob("models/**/*.stl"), *root.glob("sac/*.py"),
             root / "ppo/train.py", root / "scripts/evaluate_velocity.py",
             root / "scripts/reproduce.py"]
    return {str(p.relative_to(root)).replace("\\", "/"): sha(p)
            for p in sorted(paths) if p.is_file() and not p.name.startswith("_generated")}


def host_key(hostname):
    # Windows permits underscores that WSL drops from its DNS hostname.
    return hostname.split('.')[0].replace('_', '').lower()


def make_plan(root=ROOT):
    steps = None
    for node in ast.parse((root / "scripts/reproduce.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PPO_STEPS" for t in node.targets):
            steps = int(ast.literal_eval(node.value))
    if steps != 3_000_000:
        raise ValueError("Benchmark budget changed; review the run plan before scheduling")
    readme = (root / "README.md").read_text(encoding="utf-8")
    marker = "| Controller | figure8 / position | wrist / pose |"
    headline = readme[readme.index(marker):].split("\n\n", 1)[0]
    jobs = [dict(name=f"{task}_{cost}_seed{seed}", task=task, cost=cost,
                 seed=seed, steps=steps, envs=4)
            for seed in SEEDS for task, cost in CASES]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    total = sum(j["steps"] for j in jobs)
    return dict(created_at_utc=now(), git_commit=head, profile=PROFILE,
                total_transitions=total, concurrency=1,
                execution_host=host_key(socket.gethostname()),
                runtime_estimate=dict(hours_at_5h_per_million=total / 1_000_000 * 5,
                                      hours_at_7h_per_million=total / 1_000_000 * 7,
                                      note='Planning estimate for 18M sequential transitions; validation adds time'),
                minimum_available_gib=4.0, jobs=jobs, source_sha256=protocol_sources(root),
                frozen_baseline_headline=headline,
                baseline_gains_sha256={str(p.relative_to(root)).replace("\\", "/"): sha(p) for p in
                    (root / "results/tuned_gains_velocity_dr.json",
                     root / "results/tuned_gains_velocity_dr_wrist_pose.json")})


def verify_execution_host(plan):
    expected = plan.get('execution_host')
    current = host_key(socket.gethostname())
    if not expected:
        raise RuntimeError('SAC plan has no machine assignment; review/recreate it on the intended training machine')
    if expected != current:
        raise RuntimeError(f'SAC plan belongs to a different machine ({expected}); this host is {current}')


def verify_plan(plan, root=ROOT):
    for relative, expected in {**plan["source_sha256"], **plan["baseline_gains_sha256"]}.items():
        path = root / relative
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError(f"Pinned source or gains changed: {relative}; queue stopped for review")


def training_command(job):
    return [sys.executable, "-B", "sac/train.py", "--task", job["task"], "--cost", job["cost"],
            "--sac-profile", "standard", "--reward", "shaped", "--train-freq", "1", "--gradient-steps", "-1",
            "--seed", str(job["seed"]), "--steps", str(job["steps"]), "--envs", str(job["envs"]),
            "--models-dir", str(MODELS), "--logs-dir", str(QUEUE / "training")]


def run_manifest(job, model_root=MODELS):
    return model_root / job["name"] / f"sac_seed{job['seed']}_manifest.json"


def completed(job, model_root=MODELS, sources=None):
    path = run_manifest(job, model_root)
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "complete":
        return False
    config = value["config"]
    if config.get('sac_profile', 'standard') != 'standard' or config.get('reward_mode', 'shaped') != 'shaped':
        raise RuntimeError(f"Completed checkpoint does not match the baseline training profile: {path}")
    if (config.get("benchmark_profile") != PROFILE or config.get("task") != job["task"]
            or config.get("cost") != job["cost"] or config.get("seed") != job["seed"]
            or config.get("requested_transitions") != job["steps"]
            or value["budget"]["transitions"] != job["steps"]):
        raise RuntimeError(f"Completed checkpoint does not match plan: {path}")
    if sources and any(config.get("source_sha256", {}).get(p) != value for p, value in sources.items()):
        raise RuntimeError(f"Completed checkpoint was trained on different source: {path}")
    return True


def legacy_training_active():
    # Read process arguments; never stop or alter the existing experiment.
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().decode().split("\0")
            if (len(args) > 3 and args[2] == "sac/train.py" and "--models-dir" not in args
                    and "--task" in args and args[args.index("--task") + 1] == "circle"):
                return True
        except (OSError, UnicodeError, IndexError):
            continue
    return False


def available_gib():
    values = Path("/proc/meminfo").read_text().splitlines()
    return next(int(line.split()[1]) / 1024**2 for line in values if line.startswith("MemAvailable:"))


def summarize(rows):
    result = []
    keys = sorted({(r["scenario"], float(r["speed"])) for r in rows})
    for scenario, speed in keys:
        group = [r for r in rows if r["scenario"] == scenario and float(r["speed"]) == speed]
        per_seed, orientations, failures = [], [], 0
        for seed in SEEDS:
            subset = [r for r in group if int(r["tuning_seed"]) == seed]
            count = 4 if scenario == "held-out randomized plants" else 1
            if len(subset) != count or {int(r["plant_index"]) for r in subset} != set(range(count)):
                raise ValueError(f"Missing or duplicate plants for seed {seed} at speed {speed}")
            failed = any(str(r.get("failed", "")).lower() in ("true", "1") or
                         not math.isfinite(float(r["episode_cost"])) for r in subset)
            failures += sum(str(r.get("failed", "")).lower() in ("true", "1") or
                            not math.isfinite(float(r["episode_cost"])) for r in subset)
            if not failed:
                per_seed.append(statistics.mean(float(r["ee_rmse_mm"]) for r in subset))
                orientations.append(statistics.mean(float(r["ori_rms_deg"]) for r in subset))
        result.append(dict(scenario=scenario, speed=speed, episodes=len(group), failures=failures,
                           complete_seeds=len(per_seed),
                           ee_rmse_mm=statistics.median(per_seed) if len(per_seed) == 3 else None,
                           ori_rms_deg=statistics.median(orientations) if len(per_seed) == 3 else None,
                           speed_violations=sum(int(r["speed_constraint_count"]) for r in group),
                           acceleration_violations=sum(int(r["acceleration_constraint_count"]) for r in group),
                           mean_objective=statistics.mean(float(r["ppo_episode_cost"]) for r in group)))
    return result


def evaluate(plan):
    all_summaries = {}
    for task, cost in CASES:
        verify_plan(plan)
        tag = f"{task}_{cost}"
        original = ROOT / ("results/tuned_gains_velocity_dr.json" if task == "figure8"
                           else "results/tuned_gains_velocity_dr_wrist_pose.json")
        gains = json.loads(original.read_text())
        gains["controllers"] = {}
        gains["source_gains_sha256"] = sha(original)
        gains["note"] = "SAC-only scoring; original frozen baseline gains and results are preserved."
        descriptor = QUEUE / f"tuned_gains_velocity_dr_{tag}_sac_frozen.json"
        write_json(descriptor, gains)
        out = REPORTS / tag
        command = [sys.executable, "-B", "scripts/evaluate_velocity.py", "--task", task,
                   "--cost", cost, "--gains", str(descriptor), "--sac", "0", "1", "2",
                   "--sac-dir", str(MODELS), "--out-dir", str(out)]
        with (QUEUE / f"evaluate_{tag}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (out / f"metrics_velocity_{tag}_sac_frozen.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 60 or any(r["controller"] != "SAC" for r in rows):
            raise RuntimeError("Evaluation did not produce the planned 60 SAC episodes")
        all_summaries[tag] = summarize(rows)
        write_json(out / "summary.json", all_summaries[tag])
    verify_plan(plan)
    lines = ["# Frozen benchmark comparison with SAC", "",
             "Existing baseline entries below are preserved from README at commit "
             f"`{plan['git_commit']}`. SAC uses three fresh seeds, 3000000 transitions each, "
             "the unchanged shared environment, and the shared evaluator. No frozen baseline result file was overwritten.",
             "", plan["frozen_baseline_headline"]]
    cells = []
    for tag in ("figure8_position", "wrist_pose"):
        row = next(r for r in all_summaries[tag] if r["scenario"] == "held-out randomized plants" and r["speed"] == 1.)
        cells.append("FAIL" if row["ee_rmse_mm"] is None else
                     f"{row['ee_rmse_mm']:.2f} mm" + (f", {row['ori_rms_deg']:.2f} deg" if tag == "wrist_pose" else ""))
    lines += [f"| SAC | {cells[0]} | {cells[1]} |", "",
              "Aggregation: mean over plants per training seed, then median over the three seeds. "
              "Any failed seed marks that speed FAIL; failed prefixes are not counted as successful tracking.", ""]
    for tag, summary in all_summaries.items():
        lines += [f"## {tag}", "", "| Scenario | Speed | TCP RMSE | Failed episodes | Speed violations | Acceleration violations |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in summary:
            error = "FAIL" if row["ee_rmse_mm"] is None else f"{row['ee_rmse_mm']:.3f} mm"
            lines.append(f"| {row['scenario']} | {row['speed']:g} | {error} | {row['failures']} | "
                         f"{row['speed_violations']} | {row['acceleration_violations']} |")
        lines += ["", f"Raw episode rows and evaluator metadata: `{tag}/`.", ""]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(REPORTS / "run_plan.json", plan)


def run_queue(plan):
    verify_execution_host(plan)
    import fcntl
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Queue already running; no duplicate jobs started.", flush=True)
            return
        plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        previous = QUEUE / "status.json"
        if previous.exists():
            saved = json.loads(previous.read_text())
            if saved.get("status") == "complete" and saved.get("plan_id") == plan_id:
                print("The scheduled benchmark is already complete.", flush=True)
                return
        state = dict(status="starting", plan_id=plan_id,
                     pid=__import__("os").getpid(), started_at_utc=now(), jobs=[])
        def update(status, **values):
            state.update(status=status, updated_at_utc=now(), **values)
            write_json(QUEUE / "status.json", state)
        try:
            verify_plan(plan)
            while legacy_training_active() or available_gib() < plan["minimum_available_gib"]:
                update("waiting_for_resources", legacy_training_active=legacy_training_active(),
                       available_gib=round(available_gib(), 2))
                time.sleep(30)
            for job in plan["jobs"]:
                verify_plan(plan)
                if completed(job, sources=plan["source_sha256"]):
                    state["jobs"].append(dict(**job, status="complete", reused_completed_run=True))
                    continue
                run_dir = MODELS / job["name"]
                if run_dir.exists() and any(run_dir.glob(f"sac_seed{job['seed']}*")):
                    raise RuntimeError(f"Incomplete run protected from overwrite: {run_dir}; review before restarting")
                while available_gib() < plan["minimum_available_gib"]:
                    update("waiting_for_memory", next_job=job["name"], available_gib=round(available_gib(), 2))
                    time.sleep(30)
                entry = dict(**job, status="running", started_at_utc=now())
                state["jobs"].append(entry)
                update("training", current_job=job["name"])
                print(f"Starting {job['name']}: {job['steps']} transitions", flush=True)
                with (QUEUE / f"train_{job['name']}.log").open("w") as log:
                    process = subprocess.Popen(training_command(job), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        update("training", current_job=job["name"], training_pid=process.pid)
                        time.sleep(30)
                    if process.returncode:
                        raise RuntimeError(f"{job['name']} exited with code {process.returncode}; inspect its log")
                verify_plan(plan)
                if not completed(job, sources=plan["source_sha256"]):
                    raise RuntimeError(f"{job['name']} did not finish the exact planned budget")
                entry.update(status="complete", finished_at_utc=now())
                update("training")
            update("evaluating")
            evaluate(plan)
            update("complete", finished_at_utc=now(), report=str(REPORTS / "COMPARISON.md"))
        except BaseException as error:
            update("needs_attention", error=f"{type(error).__name__}: {error}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "status"))
    args = parser.parse_args()
    path = QUEUE / "plan.json"
    if args.action == "plan":
        if path.exists():
            raise SystemExit("Plan already exists; inspect it instead of overwriting a scheduled experiment")
        plan = make_plan()
        write_json(path, plan)
        print(json.dumps({key: plan[key] for key in
                          ('execution_host', 'total_transitions', 'runtime_estimate', 'jobs')}, indent=2))
    elif args.action == "status":
        print((QUEUE / "status.json").read_text() if (QUEUE / "status.json").exists() else "Queue has not started")
    else:
        run_queue(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
