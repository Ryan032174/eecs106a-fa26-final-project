"""Render the presentation's simulation clips (side by side, same plant and noise) with record.py.

Each clip shows the reference path (green) and the tool's path (red, deviation magnified so
sub-millimetre errors are visible; the caption always gives the true L2 error), one panel per
controller (errors drawn 10x everywhere, so clips compare), plus a still frame for the slide thumbnail. Clips that need a learned policy are
skipped (with a note) when its folder is missing, so the classical ones always render.

    python scripts/make_clips.py                 # all clips
    python scripts/make_clips.py --only figure8_velocity wrist_reference

Output: results/videos/<clip>.mp4, .gif and .png.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# name: (description, record.py arguments, folder with the PPO policy or None)
CLIPS = {
    "figure8_velocity": (
        "figure-8 at full speed: MPC, PID+g and PPO (tracking reward), velocity interface",
        ["--controllers", "MPC (feasible ref)", "PID+g (feasible ref)", "PPO", "--task", "figure8",
         "--magnify", "10", "--labels", "MPC", "PID + gravity comp.", "PPO"],
        "results/ppo_tracking_figure8"),
    "figure8_payload": (
        "figure-8 with an unmodeled +2 kg payload: MPC vs PPO (tracking reward)",
        ["--controllers", "MPC (feasible ref)", "PPO", "--task", "figure8", "--payload", "2", "--magnify", "10",
         "--labels", "MPC, +2 kg", "PPO, +2 kg"],
        "results/ppo_tracking_figure8"),
    "wrist_reference": (
        "wrist task: the same MPC on the raw joint reference vs on a feasible re-planned one",
        ["--controllers", "MPC", "MPC (feasible ref)", "--task", "wrist", "--cost", "pose", "--magnify", "10",
         "--labels", "raw reference", "speed-feasible reference"],
        None),
    "figure8_torque": (
        "figure-8 on the torque interface: CTC and MPC vs PPO on torques (t1)",
        ["--mode", "torque", "--controllers", "CTC (feasible ref)", "MPC (feasible ref)", "PPO", "--task", "figure8",
         "--magnify", "10", "--labels", "computed torque", "MPC", "RL torques"],
        "results/ppo_torque_t1_figure8"),
    "wrist_torque": (
        "wrist task on the torque interface: MPC vs PPO on torques (t1), which stops at the joint speed limit",
        ["--mode", "torque", "--controllers", "MPC (feasible ref)", "PPO", "--task", "wrist", "--cost", "pose",
         "--magnify", "10", "--labels", "MPC", "RL torques"],
        "results/ppo_torque_t1_wrist_pose"),
}
# classical gains: the median tuning seed per controller (as the rollout figure), not seed 0
COMMON = ["--width", "640", "--height", "600", "--still", "0.8", "--tuning-seed", "median"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=sorted(CLIPS), help="render only these clips")
    ap.add_argument("--ppo-root", default=str(ROOT), help="folder the policy paths are relative to")
    args = ap.parse_args(argv)
    failed = []
    for name in args.only or CLIPS:
        desc, rec, ppo = CLIPS[name]
        cmd = [sys.executable, str(ROOT / "scripts" / "record.py"), *rec, *COMMON, "--out", name]
        if ppo is not None:
            ppo_dir = (pathlib.Path(args.ppo_root) / ppo).resolve()
            if not (ppo_dir / "ppo_seed0.zip").exists():
                print(f"skip {name}: no policy at {ppo_dir}")
                continue
            cmd += ["--ppo-dir", str(ppo_dir)]
        print(f"== {name}: {desc}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(name)
    if failed:
        print("FAILED:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
