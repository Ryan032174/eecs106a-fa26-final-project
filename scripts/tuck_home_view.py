"""Tuck vs HOME view: the figure-8 around HOME_Q and around the tuck pose, two arms in one scene.

Rehearses one controller on both tasks through the hardware node's code path (hw_rehearse.py),
renders each run from the same camera with depth, and keeps per pixel whichever arm is nearer,
so both arms appear in one picture with correct occlusion. Reference paths green, tool paths red
(true scale). Output: results/videos/tuck_vs_home_<controller>_<speed>x.mp4.

    python scripts/tuck_home_view.py                                   # MPC (feasible ref), 0.25x
    python scripts/tuck_home_view.py --controller "PPO residual" --policy-file hardware/residual_figure8_position_seed0.npz
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hw_rehearse import rehearse  # noqa: E402

LABELS = {"figure8": "HOME", "figure8_tuck": "TUCK"}


def run_both(args):
    out = {}
    for task in LABELS:
        out[task] = rehearse(args.controller, gains_file=str(args.gains_file), policy_file=str(args.policy_file or ""),
                             task=task, speed=args.speed, slider=args.slider, quiet=True)
    return out


def main():
    import mujoco

    from record import caption
    from tuck_demo import tcp_path
    from ur7e_bench.model import NOMINAL, build_model
    from view import ACT_RGBA, REF_RGBA, add_floor, add_path, path_segments

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--controller", default="MPC (feasible ref)")
    ap.add_argument("--gains-file", type=pathlib.Path, default=ROOT / "results" / "tuned_gains_velocity_dr.json")
    ap.add_argument("--policy-file", type=pathlib.Path, default=None)
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--slider", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--azimuth", type=float, default=150.0)
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--distance", type=float, default=1.75)
    args = ap.parse_args()

    runs = run_both(args)
    model = build_model(NOMINAL)
    model.vis.global_.offwidth = max(args.width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(args.height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.13, -0.06, 0.30]
    cam.azimuth, cam.elevation, cam.distance = args.azimuth, args.elevation, args.distance

    tracks = {}
    for task, r in runs.items():
        t, q = np.asarray(r["data"]["t"]), np.asarray(r["data"]["q"])
        keep = t <= r["ref"].duration + 1e-9
        t, q = t[keep], q[keep]
        tcp = tcp_path(q)
        err = 1e3 * np.linalg.norm(tcp - np.array([r["ref"].p[r["ref"].index(tk)] for tk in t]), axis=1)
        tracks[task] = dict(t=t, q=q, ref_segs=path_segments(r["ref"].p), act_segs=path_segments(tcp), err=err, r=r)
        status = f"STOPPED ({r['aborted']})" if r["aborted"] else f"RMSE {r['ee_rmse_mm']:.2f} mm"
        print(f"{args.controller} {LABELS[task]}: {status}")

    dt = float(np.median(np.diff(tracks["figure8"]["t"])))
    T = max(tr["t"][-1] for tr in tracks.values())
    times = np.arange(0.0, T + 1e-9, 1.0 / args.fps)
    frames = []
    with mujoco.Renderer(model, args.height, args.width) as ren:
        for tn in times:
            rgbs, depths, lines = [], [], []
            for task, tr in tracks.items():
                k = min(int(round(tn / dt)), len(tr["t"]) - 1)
                data.qpos[:] = tr["q"][k]
                mujoco.mj_forward(model, data)
                ren.update_scene(data, camera=cam)
                add_floor(ren.scene)
                for other in tracks.values():     # both reference paths in every render
                    add_path(ren.scene, other["ref_segs"], REF_RGBA)
                n = len(tr["act_segs"])
                add_path(ren.scene, tr["act_segs"][: max(1, int(n * k / len(tr["t"])))], ACT_RGBA, width=0.004)
                rgbs.append(ren.render().copy())
                ren.enable_depth_rendering()
                depths.append(ren.render().copy())
                ren.disable_depth_rendering()
                r = tr["r"]
                state = "stopped by node" if r["aborted"] and k == len(tr["t"]) - 1 else f"error {tr['err'][k]:5.2f} mm"
                lines.append(f"{LABELS[task]}: {state}")
            img = np.where((depths[0] <= depths[1])[..., None], rgbs[0], rgbs[1])
            frames.append(caption(img, [f"{args.controller}, figure-8 at {args.speed:g}x   t {tn:4.1f} s"] + lines))
    frames += [frames[-1]] * args.fps
    out_dir = ROOT / "results" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.controller.replace(" (feasible ref)", "-feas").replace(" ", "_").replace("+", "p")
    out = out_dir / f"tuck_vs_home_{name}_{args.speed:g}x.mp4"
    import imageio.v2 as imageio
    imageio.mimsave(out, frames, fps=args.fps, macro_block_size=1)
    print("saved", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
