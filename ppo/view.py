"""Replay a real trained PPO rollout in the MuJoCo Studio browser visualizer.

Run in the working WSL environment. The recorded trajectory comes from the
shared UREnv.run harness with deterministic policy actions and saved VecNormalize
statistics. Cyan is the reference, red is the actual TCP path. No reference
motion is substituted for policy output. This replays an episode, not training.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def prepare_rollout(results_dir, seed=0, speed=1.0, scenario="heldout", plant_index=0,
                    task=None, cost=None):
    import numpy as np
    import torch
    from ur7e_bench.env import UREnv, MEASURED_JOINT_NOISE_STD
    from ur7e_bench.metrics import episode_cost, ppo_episode_cost, tracking_metrics
    from ur7e_bench.model import NOMINAL, PlantParams
    from ur7e_bench.randomization import sample_plant
    from ur7e_bench.references import TASKS

    torch.set_num_threads(1)
    pair = json.loads((Path(results_dir) / f"ppo_seed{seed}_checkpoint.json").read_text())
    saved = pair["config"]
    task, cost = task or saved.get("task", "circle"), cost or saved.get("cost", "position")
    experimental = saved.get("reward_profile") == "tracking-v3"
    if experimental:
        from ppo.experimental_controller import load_ppo
    else:
        from ur7e_bench.controllers.learned import load_ppo
    policy = load_ppo(seed, results_dir, expected_task=task, expected_cost=cost)
    if scenario == "heldout":
        rng = np.random.default_rng(9999)
        plants = [sample_plant(rng) for _ in range(4)]
        plant = plants[plant_index]
    elif scenario == "ood":
        plant = PlantParams(extra_payload_kg=2.0)
    else:
        plant = NOMINAL
    reference = TASKS[task](speed=speed)
    noise = saved.get("sensor_noise_std", 1e-4) if experimental else MEASURED_JOINT_NOISE_STD
    env = UREnv(plant=plant, mode="velocity", sensor_noise_std=noise, seed=plant_index)
    lever = .1 if cost == "pose" else 0.
    rollout = env.run(policy, reference, ori_lever_m=lever)
    report = dict(checkpoint_transitions=pair["timesteps"], policy_seed=seed, speed=speed,
                  scenario=scenario, plant_index=plant_index, task=task, cost=cost,
                  algorithm="PPO experimental" if experimental else "PPO",
                  episode_cost=episode_cost(rollout, ori_lever_m=lever),
                  ppo_episode_cost=ppo_episode_cost(rollout, policy.benchmark_config["constraint_penalty_weight"],
                                                    ori_lever_m=lever),
                  **tracking_metrics(rollout))
    return env, reference, rollout, report


def show_replay(env, reference, rollout, report, port=8766, algorithm="PPO"):
    import mujoco
    import numpy as np
    from mujoco.studio import launch_thread, messages, plugin, viewer_protocol, web_viewer
    from mujoco.studio.web import web_server
    from mujoco.studio.dear_imgui import dear_imgui as imgui
    from unittest.mock import patch

    class Overlay(plugin.ViewerPlugin):
        @messages.handler
        def model_ready(self, event: messages.PostModelEvent):
            self.viewer.extra_geoms.clear()

            def sphere(position, radius, color):
                geom = mujoco.MjvGeom()
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                                   np.full(3, radius), position, np.eye(3).ravel(), np.array(color))
                self.viewer.extra_geoms.append(geom)
                return geom

            # Stay below the browser renderer's extra-geometry limit.
            for path, color in ((reference.p, [0.05, .85, 1, 1]),
                                (rollout.tcp, [1, .2, .12, 1])):
                for index in np.linspace(0, len(path) - 1, 24, dtype=int):
                    sphere(path[index], .0025, color)
            self.target = sphere(reference.p[0], .009, [0.05, .85, 1, 1])
            self.actual = sphere(rollout.tcp[0], .007, [1, .2, .12, 1])

        @messages.handler
        def update(self, event: messages.UpdateEvent):
            if hasattr(self, "target"):
                self.target.pos[:] = reference.p[reference.index(self.viewer.data.time)]
                self.actual.pos[:] = self.viewer.data.site_xpos[self.viewer.model.site("tcp").id]

        @messages.handler
        def gui(self, event: messages.BuildGuiEvent):
            visible = imgui.Begin(f"Trained {algorithm} replay")
            if visible:
                imgui.TextUnformatted(f"Checkpoint: {report['checkpoint_transitions']:,} training steps")
                imgui.TextUnformatted(f"{report.get('task', 'circle')} x{report['speed']:g}; {report['scenario']} plant {report['plant_index']}")
                imgui.TextUnformatted(f"Cyan: target trajectory and target TCP. Red: measured {algorithm} TCP path.")
                imgui.TextUnformatted(f"Episode TCP RMSE: {report['ee_rmse_mm']:.2f} mm")
                imgui.TextUnformatted(f"Failure: {report['failed']} {report['failure_reason']}")
                imgui.TextUnformatted("Looping a recorded deterministic policy rollout at real time.")
            imgui.End()

    config = viewer_protocol.ViewerConfig(title=f"Trained {algorithm} trajectory replay", gfx="web", http_port=port)
    original_bind = web_server.bind_public_socket

    def target(endpoint):
        # The installed SDK binds all interfaces by default; keep this local.
        with patch.object(web_server, "bind_public_socket", side_effect=lambda host, p: original_bind("127.0.0.1", p)):
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [.0, .0, .4]
            camera.distance, camera.azimuth, camera.elevation = 1.7, 135, -25
            viewer = web_viewer.WebViewer(config, endpoint, plugins=[Overlay()], camera=camera)
            viewer_protocol.run_viewer_loop(viewer)

    with launch_thread.launch_thread(target) as handle:
        handle.set_model(env.model, data=env.data)
        print(f"{algorithm} viewer: http://localhost:{port}", flush=True)
        start = time.perf_counter()
        while handle.is_running():
            t = (time.perf_counter() - start) % float(rollout.t[-1])
            index = min(int(np.searchsorted(rollout.t, t)), len(rollout.t) - 1)
            env.data.qpos[:] = rollout.q[index]
            env.data.qvel[:] = rollout.qd[index]
            env.data.time = rollout.t[index]
            mujoco.mj_forward(env.model, env.data)
            handle.sync(env.model, env.data)
            time.sleep(1 / 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "ppo/models/ppo_pure_circle_1p5m_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--scenario", choices=("heldout", "nominal", "ood"), default="heldout")
    parser.add_argument("--plant-index", type=int, choices=range(4), default=0)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    env, ref, rollout, report = prepare_rollout(args.results_dir, args.seed, args.speed, args.scenario, args.plant_index)
    from ppo.train import write_json
    import numpy as np
    destination = args.results_dir / "preview"
    destination.mkdir(exist_ok=True)
    write_json(destination / "metrics.json", report)
    np.savez_compressed(destination / "rollout.npz", t=rollout.t, q=rollout.q, qd=rollout.qd,
                        tcp=rollout.tcp, tcp_ref=rollout.tcp_ref)
    print(json.dumps(report, indent=2), flush=True)
    if not args.export_only:
        show_replay(env, ref, rollout, report, args.port, algorithm=report["algorithm"])


if __name__ == "__main__":
    main()
