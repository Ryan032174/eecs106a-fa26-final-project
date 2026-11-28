"""Replay the selected SAC policy against its circle reference in a browser."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from sac.controller import load_sac
    from ppo.view import show_replay
    from ppo.train import write_json
    from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD
    from ur7e_bench.metrics import tracking_metrics
    from ur7e_bench.randomization import sample_plant
    from ur7e_bench.references import circle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "sac/models/frozen")
    parser.add_argument("--experimental", action="store_true",
                        help="explicitly replay an old tracking-v3 checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    controller = load_sac(args.models_dir, args.seed, task="circle", allow_experimental=args.experimental)
    plant = sample_plant(np.random.default_rng(9999))
    ref = circle(args.speed)
    env = UREnv(plant=plant, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=0)
    rollout = env.run(controller, ref)
    directory = args.models_dir / (f"circle_seed{args.seed}" if args.experimental else f"circle_position_seed{args.seed}")
    pair = json.loads((directory / f"sac_seed{args.seed}_checkpoint.json").read_text())
    report = dict(algorithm="SAC experimental" if args.experimental else "SAC",
                  checkpoint_transitions=pair["timesteps"], speed=args.speed,
                  scenario="heldout", plant_index=0, **tracking_metrics(rollout))
    destination = directory / "preview"
    destination.mkdir(exist_ok=True)
    write_json(destination / "metrics.json", report)
    np.savez_compressed(destination / "rollout.npz", t=rollout.t, q=rollout.q,
                        qd=rollout.qd, tcp=rollout.tcp, tcp_ref=rollout.tcp_ref)
    print(json.dumps(report, indent=2), flush=True)
    if not args.export_only:
        show_replay(env, ref, rollout, report, args.port, algorithm=report["algorithm"])


if __name__ == "__main__":
    main()
