"""Print the folder holding trained PPO policies for a setup (for queue scripts).

    python scripts/find_policy_dir.py --task figure8 --cost position --interface t1 --reward tracking
    python scripts/find_policy_dir.py --task wrist --cost pose --residual

Searches results/ for ppo_seed<N>_checkpoint.json whose recorded config matches. Prints
"<folder relative to the repo> <seeds>" for the folder with the most seeds (ties: newest), or
nothing (exit 1) when no folder matches.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def find(task, cost, interface=None, reward=None, residual=False, root=ROOT / "results"):
    best = None
    for d in sorted({p.parent for p in root.rglob("ppo_seed*_checkpoint.json")}):
        if any(part.endswith("_checkpoints") for part in d.parts):   # intermediate checkpoints of a run
            continue
        seeds = []
        for f in d.glob("ppo_seed*_checkpoint.json"):
            m = re.fullmatch(r"ppo_seed(\d+)_checkpoint\.json", f.name)
            if not m or not (d / f"ppo_seed{m.group(1)}.zip").exists():
                continue
            cfg = json.loads(f.read_text()).get("config", {})
            if (cfg.get("task", "figure8"), cfg.get("cost", "position")) != (task, cost):
                continue
            if bool(cfg.get("residual_base")) != residual:
                continue
            if interface and cfg.get("policy_interface", "v1") != interface:
                continue
            if reward and cfg.get("reward_mode") != reward:
                continue
            seeds.append(int(m.group(1)))
        if seeds:
            key = (len(seeds), max(p.stat().st_mtime for p in d.glob("ppo_seed*.zip")))
            if best is None or key > best[0]:
                best = (key, d, sorted(seeds))
    return None if best is None else (best[1], best[2])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="figure8")
    ap.add_argument("--cost", default="position")
    ap.add_argument("--interface", help="v1 (50 Hz velocity), v2 (100 Hz + integral), r100 / r250 (v1 at 100 / 250 Hz), t1, t2")
    ap.add_argument("--reward", help="shaped, exact or tracking")
    ap.add_argument("--residual", action="store_true")
    args = ap.parse_args(argv)
    hit = find(args.task, args.cost, args.interface, args.reward, args.residual)
    if hit is None:
        return 1
    d, seeds = hit
    print(d.relative_to(ROOT).as_posix(), " ".join(map(str, seeds)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
