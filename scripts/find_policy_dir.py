"""Print the folder holding trained PPO policies for a setup (for queue scripts).

    python scripts/find_policy_dir.py --task figure8 --cost position --interface t1 --reward tracking
    python scripts/find_policy_dir.py --task wrist --cost pose --residual
    python scripts/find_policy_dir.py --task wrist --cost pose --interface v1 --feasible-ref --steps 3000000

Searches results/ (not results/checks/) for ppo_seed<N>_checkpoint.json whose recorded config
matches, including feasible_ref (default: policies that track the raw reference) and, with --steps,
requested_transitions. Prints "<folder relative to the repo> <seeds>" for the folder with the most
seeds, or nothing (exit 1) when no folder matches. If two or more folders tie for the most seeds,
prints the candidates to stderr and exits 3 instead of guessing (2 is argparse usage errors).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Ambiguous(Exception):
    """Two or more folders tie for the most seeds; .candidates lists (folder, seeds)."""

    def __init__(self, candidates):
        super().__init__(f"{len(candidates)} folders tie for the most seeds")
        self.candidates = candidates


def find(task, cost, interface=None, reward=None, residual=False, root=ROOT / "results",
         feasible_ref=False, steps=None):
    best = []
    for d in sorted({p.parent for p in root.rglob("ppo_seed*_checkpoint.json")}):
        if any(part.endswith("_checkpoints") for part in d.parts):   # intermediate checkpoints of a run
            continue
        if d.relative_to(root).parts[:1] == ("checks",):            # protocol-check runs, not the benchmark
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
            if bool(cfg.get("feasible_ref")) != feasible_ref:
                continue
            if steps is not None and cfg.get("requested_transitions") != steps:
                continue
            seeds.append(int(m.group(1)))
        if seeds:
            if not best or len(seeds) > len(best[0][1]):
                best = [(d, sorted(seeds))]
            elif len(seeds) == len(best[0][1]):
                best.append((d, sorted(seeds)))
    if len(best) > 1:
        raise Ambiguous(best)
    return best[0] if best else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="figure8")
    ap.add_argument("--cost", default="position")
    ap.add_argument("--interface", help="v1 (50 Hz velocity), v2 (100 Hz + integral), r100 / r250 (v1 at 100 / 250 Hz), t1, t2")
    ap.add_argument("--reward", help="shaped, exact or tracking")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--feasible-ref", action="store_true",
                    help="only policies trained with --feasible-ref (default: only those without)")
    ap.add_argument("--steps", type=int, default=None, help="only runs with this many requested transitions")
    args = ap.parse_args(argv)
    try:
        hit = find(args.task, args.cost, args.interface, args.reward, args.residual,
                   feasible_ref=args.feasible_ref, steps=args.steps)
    except Ambiguous as e:
        print("find_policy_dir: several folders tie for the most seeds; narrow with --steps/--interface/"
              "--reward or move one away:", file=sys.stderr)
        for d, seeds in e.candidates:
            print(" ", d.relative_to(ROOT).as_posix(), " ".join(map(str, seeds)), file=sys.stderr)
        return 3
    if hit is None:
        return 1
    d, seeds = hit
    print(d.relative_to(ROOT).as_posix(), " ".join(map(str, seeds)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
