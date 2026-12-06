"""Wait for one existing PPO trainer, score its selected policy, and open a replay."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--state-file", type=Path, default=ROOT / "ppo/logs/frozen_benchmark/status.json")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "ppo/models/frozen/figure8_position")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "ppo/reports/single_figure8_position_seed0")
    args = parser.parse_args()
    state_path = args.state_file
    queue = state_path.parent
    state = json.loads(state_path.read_text())
    if not state.get("single_run"):
        raise SystemExit("Restrict the existing queue to one model before starting this watcher")
    trainer, parent = state["training_pid"], state["pid"]
    models = args.models_dir
    manifest_path = models / "ppo_seed0_manifest.json"
    out = args.report_dir
    expected_steps = state["jobs"][0]["steps"]
    out.mkdir(parents=True, exist_ok=True)

    def update(status, **values):
        state.update(status=status, updated_at_utc=datetime.now(timezone.utc).isoformat(), **values)
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(state_path)

    try:
        while True:
            try:
                manifest = json.loads(manifest_path.read_text())
            except (json.JSONDecodeError, FileNotFoundError):
                time.sleep(1)  # Trainer may be replacing its manifest at this instant.
                continue
            if manifest["status"] == "complete":
                break
            try:
                cmd = (Path("/proc") / str(trainer) / "cmdline").read_bytes()
            except FileNotFoundError:
                raise RuntimeError("PPO trainer exited before completing; inspect its training log")
            if b"ppo/train.py" not in cmd:
                raise RuntimeError("The recorded trainer PID no longer belongs to PPO")
            update("training_single_run")
            time.sleep(30)
        if manifest["budget"]["transitions"] != expected_steps:
            raise RuntimeError("The single run did not complete its requested transition budget")
        if manifest["config"]["task"] != "figure8" or manifest["config"]["cost"] != "position":
            raise RuntimeError("This evaluation runner expects figure8 / position")
        # The batch parent was suspended, not the trainer. Retire it without ever
        # allowing it to schedule the five cancelled jobs.
        try:
            cmd = (Path("/proc") / str(parent) / "cmdline").read_bytes()
            if b"ppo/benchmark.py" in cmd:
                os.kill(parent, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except FileNotFoundError:
            pass
        for relative, expected in manifest["config"]["source_sha256"].items():
            if relative.startswith(("ur7e_bench/", "models/")):
                if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Scientific source changed during training: {relative}")
        update("evaluating_single_run")
        gains = json.loads((ROOT / "results/tuned_gains_velocity_dr.json").read_text())
        gains["controllers"] = {}
        gains["note"] = "Single-seed PPO evaluation; frozen baseline gains are preserved."
        descriptor = queue / "tuned_gains_velocity_dr_figure8_position_single_seed0.json"
        descriptor.write_text(json.dumps(gains, indent=2))
        command = [sys.executable, "-B", "scripts/evaluate_velocity.py", "--task", "figure8",
                   "--cost", "position", "--gains", str(descriptor), "--ppo", "0",
                   "--ppo-dir", str(models), "--out-dir", str(out)]
        with (queue / "evaluate_single.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (out / "metrics_velocity_figure8_position_single_seed0.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 20:
            raise RuntimeError("Expected 20 full evaluation episodes for this one model")
        summary = []
        for scenario in dict.fromkeys(row["scenario"] for row in rows):
            group = [r for r in rows if r["scenario"] == scenario]
            failures = sum(r["failed"].lower() in ("true", "1") for r in group)
            summary.append(dict(scenario=scenario, episodes=len(group), failures=failures,
                                ee_rmse_mm=None if failures else statistics.mean(float(r["ee_rmse_mm"]) for r in group),
                                speed_violations=sum(int(r["speed_constraint_count"]) for r in group),
                                acceleration_violations=sum(int(r["acceleration_constraint_count"]) for r in group),
                                mean_objective=statistics.mean(float(r["ppo_episode_cost"]) for r in group)))
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        lines = ["# One-model PPO evaluation", "", f"Figure-eight / position, seed 0; {expected_steps} training transitions.",
                 f"Selected checkpoint: {manifest['best']['transitions']} transitions.",
                 f"PPO profile: {manifest['config'].get('ppo_profile', 'standard')}.",
                 f"Training reward: {manifest['config']['reward_mode']}.",
                 "Only one training seed was run.", "",
                 "| Scenario | Episodes | TCP RMSE | Failures | Speed violations | Acceleration violations |",
                 "|---|---:|---:|---:|---:|---:|"]
        for row in summary:
            error = "FAIL" if row["ee_rmse_mm"] is None else f"{row['ee_rmse_mm']:.3f} mm"
            lines.append(f"| {row['scenario']} | {row['episodes']} | {error} | {row['failures']} | "
                         f"{row['speed_violations']} | {row['acceleration_violations']} |")
        lines += ["", "These are single-training-seed results, not a three-seed benchmark estimate."]
        if "clear_win_gate" in state:
            gate = state["clear_win_gate"]
            final_validation = manifest["checkpoints"][-1]["validation"]
            clear_win = (final_validation["transitions"] == gate["reference_step"]
                         and final_validation["failures"] == 0
                         and final_validation["speed_constraint_count"] == 0
                         and final_validation["acceleration_constraint_count"] == 0
                         and final_validation["ee_rmse_mm"] <= gate["max_rmse_mm"]
                         and final_validation["ppo_episode_cost"] <= gate["max_exact_objective"])
            comparison = dict(baseline_validation_rmse_mm=gate["baseline_validation_rmse_mm"],
                              pilot_final_validation=final_validation, clear_win=clear_win, criteria=gate,
                              additional_seeds_started=False)
            (out / "validation_comparison.json").write_text(json.dumps(comparison, indent=2))
            lines += ["", f"Baseline validation at 1M: {gate['baseline_validation_rmse_mm']:.3f} mm.",
                      f"Pilot final validation at 1M: {final_validation['ee_rmse_mm']:.3f} mm; "
                      f"{final_validation['failures']} failures.",
                      f"Clear win under the predeclared 20% improvement gate: {clear_win}.",
                      "No additional seeds or tasks were automatically started."]
            state["validation_comparison"] = comparison
        (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        update("starting_single_model_viewer", report=str(out / "REPORT.md"))
        viewer_log = (queue / "single_viewer.log").open("w")
        viewer = subprocess.Popen([sys.executable, "-B", "ppo/view.py", "--results-dir", str(models),
                                   "--seed", "0", "--port", str(args.port)], cwd=ROOT,
                                  stdout=viewer_log, stderr=subprocess.STDOUT)
        url = f"http://localhost:{args.port}"
        for _ in range(90):
            if viewer.poll() is not None:
                raise RuntimeError("Trajectory viewer exited; inspect single_viewer.log")
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("Trajectory viewer did not become ready")
        state["jobs"][0].update(status="complete")
        update("complete_single_run", viewer_url=url, evaluation=summary)
        powershell = shutil.which("powershell.exe")
        if powershell:
            subprocess.run([powershell, "-NoProfile", "-Command", f"Start-Process '{url}'"], check=True)
        print(json.dumps(dict(report=str(out / "REPORT.md"), viewer_url=url, evaluation=summary)), flush=True)
        viewer.wait()  # Keep the WSL client and interactive replay alive.
    except BaseException as error:
        update("needs_attention", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
