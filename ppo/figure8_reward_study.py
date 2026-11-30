"""One-million-step tracking_1mm_bonus pilot and a ledger for three PPO rewards.

Training/scoring run sequentially to fit WSL memory. Infrastructure-failed wrist
artifacts are archived, never deleted; their existing queue is recovered after
the requested new pilot. Pinned training/evaluation source files stay unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo.benchmark import now, protocol_sources, write_json
from ppo.reward_experiments import read_json
from ppo.reward_catalog import plot_signals
from ppo.score_reward_variant import score

QUEUE = ROOT / "ppo/logs/tracking_1mm_bonus_figure8_position_1m_seed0"
REPORTS = ROOT / "ppo/reports/figure8_reward_comparison"
MODELS = ROOT / "ppo/models/tracking_1mm_bonus_figure8_position_1m_seed0"
WRIST = ROOT / "ppo/logs/wrist_reward_comparison"
CASES = (("baseline", "ppo/models/frozen/figure8_position"),
         ("tracking", "ppo/models/tracking_figure8_position_1m_seed0"),
         ("tracking_1mm_bonus", "ppo/models/tracking_1mm_bonus_figure8_position_1m_seed0"))


def command_for_pilot():
    return [sys.executable, "-B", "ppo/train_reward_variant.py", "--reward", "tracking_1mm_bonus",
            "--task", "figure8", "--cost", "position", "--seed", "0", "--steps", "1000000",
            "--envs", "4", "--rollout-steps", "1000", "--batch-size", "1000", "--interface", "v1",
            "--ppo-profile", "standard", "--out-dir", str(MODELS), "--tensorboard-dir", str(QUEUE / "tensorboard")]


def max_logged_steps(directory, manifest):
    steps = manifest.get("budget", {}).get("transitions", 0)
    path = directory / "ppo_seed0_log/progress.csv"
    if path.exists():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("time/total_timesteps"):
                    steps = max(steps, int(float(row["time/total_timesteps"])))
    return steps


def refresh(state):
    entries = []
    for name, relative in CASES:
        directory = ROOT / relative
        manifest = read_json(directory / "ppo_seed0_manifest.json") or {}
        pair = read_json(directory / "ppo_seed0_checkpoint.json") or {}
        config = manifest.get("config", {})
        history = manifest.get("checkpoints", [])
        at_1m = next((r["validation"] for r in reversed(history) if r["validation"]["transitions"] == 1_000_000), None)
        entries.append(dict(name=name, cli_reward=config.get("reward_mode", name), task="figure8", cost="position", seed=0,
                    status=manifest.get("status", state["status"] if name == "tracking_1mm_bonus" else "missing"),
                    model_dir=relative, requested_steps=config.get("requested_transitions", 1_000_000),
                    actual_steps=max_logged_steps(directory, manifest), selected_step=pair.get("timesteps"),
                    best_validation=manifest.get("best"), validation_at_1m=at_1m,
                    policy_sha256=pair.get("policy_sha256"), normalization_sha256=pair.get("vecnorm_sha256"),
                    training_git_commit=config.get("git_commit"),
                    training_reward_profile=config.get("training_reward_profile", config.get("reward_mode")),
                    evaluation=read_json(REPORTS / name / "summary.json")))
    write_json(REPORTS / "registry.json", dict(updated_at_utc=now(), run_status=state["status"], experiments=entries,
               reward_definitions="reward_definitions.json", raw_training_returns_comparable=False,
               note="Baseline was interrupted after more than 1M steps; its selected checkpoint and 1M validation are reported separately.",
               infrastructure_interruptions=read_json(REPORTS / "infrastructure_interruptions.json") or []))
    columns = ("name", "cli_reward", "status", "requested_steps", "actual_steps", "selected_step", "model_dir")
    with (REPORTS / "experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
    rows = [dict(reward=entry["name"], **row) for entry in entries for row in entry["evaluation"] or []]
    if rows:
        with (REPORTS / "heldout_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def process_command(pid):
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ")
    except FileNotFoundError:
        return b""


def archive_failed_wrist():
    state = read_json(WRIST / "status.json")
    if not state:
        return
    # The failed trainer was explicitly stopped; let its existing controller record the exit.
    for _ in range(45):
        if b"ppo/reward_experiments.py run" not in process_command(state["pid"]):
            break
        time.sleep(1)
    else:
        raise RuntimeError("Wrist controller is still active; refusing concurrent training")
    state = read_json(WRIST / "status.json")
    interruptions = read_json(REPORTS / "infrastructure_interruptions.json") or []
    for job in state["jobs"]:
        directory = ROOT / job["model_dir"]
        manifest = read_json(directory / "ppo_seed0_manifest.json")
        log = WRIST / f"train_{job['reward']}.log"
        if not manifest or manifest["status"] != "failed" or not log.exists() or "Cannot allocate memory" not in log.read_text():
            continue
        model_root = (ROOT / "ppo/models").resolve()
        archive = directory.with_name(directory.name + "_memory_failure_" + str(int(time.time())))
        if directory.is_symlink() or not directory.resolve().is_relative_to(model_root) or not archive.resolve().is_relative_to(model_root):
            raise RuntimeError("Archive paths must stay inside PPO models")
        actual = max_logged_steps(directory, manifest)
        directory.rename(archive)
        (archive / "training_failure.log").write_bytes(log.read_bytes())
        interruptions.append(dict(experiment=job["name"], reason="WSL memory allocation failure during overlapping checks",
                     archived_model_dir=str(archive.relative_to(ROOT)), logged_transitions=actual,
                     archived_at_utc=now(), recovery="Retry same seed from scratch after the new pilot; failed compute retained separately"))
        job.update(status="queued", failed_attempt_archive=str(archive.relative_to(ROOT)))
    write_json(REPORTS / "infrastructure_interruptions.json", interruptions)
    state.update(status="waiting_for_tracking_1mm_bonus", recovery_note="Memory-failed artifacts archived; retry scheduled after new pilot")
    write_json(WRIST / "status.json", state)


def recover_wrist_queue(update):
    # Existing queue source remains pinned. Repair only legacy-metadata scoring failures.
    for _ in range(4):
        state = read_json(WRIST / "status.json")
        if not state or state["status"] == "complete":
            return
        for job in state["jobs"]:
            manifest = read_json(ROOT / job["model_dir"] / "ppo_seed0_manifest.json")
            if manifest and manifest["status"] == "complete" and not (ROOT / job["report_dir"] / "summary.json").exists():
                score(ROOT / job["model_dir"], ROOT / job["report_dir"], job["reward"])
        with (WRIST / "recovery_console.log").open("a") as log:
            child = subprocess.Popen([sys.executable, "-B", "ppo/reward_experiments.py", "run"],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                update("complete", wrist_recovery="running")
                time.sleep(30)
        state = read_json(WRIST / "status.json")
        if state["status"] == "complete":
            update("complete", wrist_recovery="complete")
            return
        error = state.get("error", "")
        if "Evaluation failed" not in error:
            raise RuntimeError(f"Wrist recovery stopped: {error}")
    raise RuntimeError("Wrist recovery retry limit reached")


def run():
    import fcntl
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (MODELS / "ppo_seed0_manifest.json").exists():
            raise RuntimeError("Pilot already exists; inspect status rather than starting a duplicate")
        state = dict(status="preparing", pid=os.getpid(), started_at_utc=now(), requested_steps=1_000_000,
                     seed=0, reward="tracking_1mm_bonus", task="figure8", cost="position")

        def update(status, **values):
            state.update(status=status, updated_at_utc=now(), **values)
            write_json(QUEUE / "status.json", state)
            refresh(state)

        update("preparing")
        plot_signals(REPORTS)
        sources = protocol_sources(ROOT)
        write_json(QUEUE / "run_plan.json", dict(command=command_for_pilot(), source_sha256=sources,
                   created_at_utc=now(), maximum_concurrent_trainers=1, seed=0, steps=1_000_000))

        def verify():
            from ppo.benchmark import sha
            if any(sha(ROOT / path) != digest for path, digest in sources.items()):
                raise RuntimeError("Pinned source changed during the reward study")

        try:
            archive_failed_wrist()
            update("scoring_existing_models")
            for name, relative in CASES[:2]:
                if not (REPORTS / name / "summary.json").exists():
                    score(ROOT / relative, REPORTS / name, name)
                update("scoring_existing_models")
            prior = read_json(ROOT / "ppo/logs/tracking_figure8_position_1m_seed0/status.json")
            if prior and prior["status"] == "needs_attention":
                prior.update(status="complete_single_run", original_evaluation_error=prior.pop("error", None),
                             corrected_evaluation=str(REPORTS / "tracking"))
                prior["jobs"][0]["status"] = "complete"
                write_json(ROOT / "ppo/logs/tracking_figure8_position_1m_seed0/status.json", prior)
            verify()
            mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            if int(mem["MemAvailable"].split()[0]) / 1024**2 < 3.:
                raise RuntimeError("Insufficient WSL memory headroom for four PPO workers")
            command = command_for_pilot()
            with (QUEUE / "training.log").open("w") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while child.poll() is None:
                    update("training", training_pid=child.pid, command=command)
                    time.sleep(30)
                if child.returncode:
                    raise RuntimeError("New PPO training failed; inspect training.log")
            manifest = read_json(MODELS / "ppo_seed0_manifest.json")
            if manifest["status"] != "complete" or manifest["budget"]["transitions"] != 1_000_000:
                raise RuntimeError("New PPO did not finish exactly one million steps")
            verify()
            update("evaluating")
            score(MODELS, REPORTS / "tracking_1mm_bonus", "tracking_1mm_bonus")
            update("complete", completed_at_utc=now())
        except BaseException as error:
            update("needs_attention", error=f"{type(error).__name__}: {error}")
            raise
        try:
            recover_wrist_queue(update)
        except Exception as error:
            update("complete", wrist_recovery="needs_attention", wrist_recovery_error=str(error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status"))
    args = parser.parse_args()
    if args.command == "run":
        run()
    else:
        print(json.dumps(read_json(QUEUE / "status.json"), indent=2))
