"""Record controller rollouts as GIF/MP4 clips for slides (offscreen, no window needed).

Same simulation as view.py (same gains, noise, plant), rendered offscreen with the
reference path (green) and the tool's actual path (red) drawn in, plus a caption with
the controller name and its live L2 position error and tool tilt. When the task has a
target orientation, the tool axis is drawn too (0.1 m long, the pose cost's lever arm):
target grey, actual amber, so a tilted tool shows as two diverging sticks. Give several controllers to put
them side by side in one clip, all on the same plant, noise stream and reference.

    python scripts/record.py --controllers "MPC (feasible ref)" NMPC --task wrist --cost pose
    python scripts/record.py --controllers MPC PPO --magnify 20
    python scripts/record.py --controllers "MPC (feasible ref)" PPO --task wrist --cost pose \\
        --ppo-dir results/ppo_wrist_pose
    python scripts/record.py --mode torque --controllers CTC "MPC (feasible ref)" --task wrist --cost pose

Output: results/videos/<name>.gif (always; Pillow ships with matplotlib) and .mp4 when
imageio + imageio-ffmpeg are installed (pip install imageio imageio-ffmpeg).
--magnify N draws the actual path N times further from the reference than it really is
(errors are fractions of a millimetre; the caption always shows the true error).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from view import ACT_RGBA, REF_RGBA, add_floor, add_path, make_controller, path_segments, simulate  # noqa: E402
from ur7e_bench.controllers.factory import NAMES, TORQUE_NAMES  # noqa: E402
from ur7e_bench.metrics import tracking_metrics  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402


def median_seed(name, mode, task, cost, speed):
    """Tuning seed whose held-out L2 position RMSE (mean over plants, completed runs only) is the median at this speed."""
    import csv
    sfx = ("" if task == "figure8" else "_" + task) + ("" if cost == "position" else "_" + cost)
    path = ROOT / "results" / f"metrics_{mode}{sfx}.csv"
    per = {}
    if name not in ("PPO", "PPO residual") and path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if (row["controller"] == name and abs(float(row["speed"]) - speed) < 1e-9
                        and row["scenario"].startswith("held-out")
                        and str(row.get("failed")) not in ("True", "true", "1")):
                    per.setdefault(int(row["tuning_seed"]), []).append(float(row["ee_rmse_mm"]))
    if not per:
        return 0
    ranked = sorted(per, key=lambda s: np.mean(per[s]))
    seed = ranked[len(ranked) // 2]
    print(f"{name}: tuning seed {seed} (median held-out L2 position RMSE at {speed:g}x)")
    return seed


AXIS_LEN = 0.1   # m: drawn tool-axis length, equal to the pose cost's orientation lever
AXIS_REF_RGBA = np.array([0.85, 0.85, 0.85, 1.0], dtype=np.float32)   # target tool axis: light grey
AXIS_ACT_RGBA = np.array([0.93, 0.63, 0.0, 1.0], dtype=np.float32)    # actual tool axis: amber


def tilt_deg(r):
    """Per-sample orientation error angle (deg) between the TCP frame and its target, or None."""
    if r.tcp_R is None or r.tcp_R_ref is None:
        return None
    rel = np.einsum("ij,nik->njk", np.asarray(r.tcp_R_ref), r.tcp_R)      # R_ref^T R
    return np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def auto_camera(path, azimuth=None, elevation=None, distance=None):
    """Look at the path face-on (along its plane's normal, from outside the robot), framed tightly."""
    import mujoco
    center = path.mean(axis=0)
    _, _, vt = np.linalg.svd(path - center, full_matrices=False)
    normal = vt[-1]                                   # direction of least spread = plane normal
    if normal @ (center - np.array([0.0, 0.0, center[2]])) < 0:
        normal = -normal                              # camera on the side away from the base axis
    forward = -normal                                 # camera looks toward the path
    cam = mujoco.MjvCamera()
    cam.lookat[:] = center
    cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0])) if azimuth is None else azimuth
    cam.elevation = float(np.clip(np.degrees(np.arcsin(forward[2])), -60, 30)) if elevation is None else elevation
    extent = float(np.ptp(path, axis=0).max())
    cam.distance = max(0.3, 3.2 * extent) if distance is None else distance
    return cam


def render_rollout(env, r, width, height, fps, magnify, slowmo, cam=None):
    """Frames (H, W, 3) of one rollout and the matching sample indices."""
    import mujoco
    actual = r.tcp_ref + magnify * (r.tcp - r.tcp_ref)
    ref_segs, act_segs = path_segments(r.tcp_ref), path_segments(actual)
    has_ori = r.tcp_R is not None and r.tcp_R_ref is not None
    if has_ori:
        z_ref = np.asarray(r.tcp_R_ref)[:, 2]                 # tool axis = TCP site z
        z_act = r.tcp_R[:, :, 2]
        z_draw = z_ref + magnify * (z_act - z_ref)             # same exaggeration as the path
        z_draw /= np.linalg.norm(z_draw, axis=1, keepdims=True)
    dt = float(np.median(np.diff(r.t)))
    stride = max(1, int(round(1.0 / (fps * dt * slowmo))))
    idx = list(range(0, len(r.t), stride))
    cam = cam or auto_camera(r.tcp_ref)
    frames = []
    # allow frames larger than the model's default 640x480 offscreen buffer, and light the scene
    # for slides (the defaults render the black arm very dark)
    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    env.model.vis.headlight.ambient[:] = np.maximum(env.model.vis.headlight.ambient, 0.35)
    env.model.vis.headlight.diffuse[:] = np.maximum(env.model.vis.headlight.diffuse, 0.7)
    with mujoco.Renderer(env.model, height, width) as renderer:
        for k in idx:
            env.data.qpos[:] = r.q[k]
            mujoco.mj_forward(env.model, env.data)
            renderer.update_scene(env.data, camera=cam)
            scn = renderer.scene
            add_floor(scn)
            add_path(scn, ref_segs, REF_RGBA)
            add_path(scn, act_segs[: max(1, int(len(act_segs) * k / len(r.t)))], ACT_RGBA)
            if has_ori:   # tool axis, AXIS_LEN long (= the pose cost's lever): target grey, actual amber
                tip = actual[k]
                add_path(scn, [(tip, tip + AXIS_LEN * z_ref)], AXIS_REF_RGBA, width=0.004)
                add_path(scn, [(tip, tip + AXIS_LEN * z_draw[k])], AXIS_ACT_RGBA, width=0.004)
            frames.append(renderer.render().copy())
    return frames, idx


def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


def caption(img, lines, label=None):
    """Small caption lines top-left; an optional big panel label (readable on a projector) at the bottom."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    font = _font(max(14, im.height // 28))
    if label:
        big = _font(max(20, im.height // 13))
        bb = draw.textbbox((0, 0), label, font=big)
        x, yb = (im.width - (bb[2] - bb[0])) // 2, im.height - (bb[3] - bb[1]) - im.height // 20
        draw.text((x + 2, yb + 2), label, fill=(0, 0, 0), font=big)
        draw.text((x, yb), label, fill=(250, 250, 248), font=big)
    y = 8
    for text in lines:
        draw.text((11, y + 1), text, fill=(0, 0, 0), font=font)
        draw.text((10, y), text, fill=(240, 239, 236), font=font)
        y += int(font.size * 1.3) if hasattr(font, "size") else 14
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="velocity", choices=("velocity", "torque"))
    ap.add_argument("--controllers", nargs="+", default=["MPC"],
                    help="one or more of: " + ", ".join(sorted(set(NAMES + TORQUE_NAMES)) + ["PPO"]))
    ap.add_argument("--task", default="figure8", choices=sorted(TASKS))
    ap.add_argument("--cost", default="position", choices=("position", "pose"))
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--payload", type=float, default=0.0, help="unmodeled extra payload, kg")
    ap.add_argument("--tuning-seed", default="0",
                    help="classical gains seed: 0, 1, 2 or 'median' (per controller, the seed with the median "
                         "held-out L2 position RMSE at this speed, as make_rollout_figure.py; what make_clips.py uses)")
    ap.add_argument("--ppo-seed", type=int, default=0)
    ap.add_argument("--ppo-dir", type=pathlib.Path, default=None)
    ap.add_argument("--magnify", type=float, default=1.0)
    ap.add_argument("--slowmo", type=float, default=1.0, help="play this many times slower than real time")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=640, help="width of each controller's panel")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--wide", action="store_true", help="show the whole arm instead of framing the path")
    ap.add_argument("--azimuth", type=float, help="camera azimuth, deg (default: face-on to the path)")
    ap.add_argument("--elevation", type=float, help="camera elevation, deg")
    ap.add_argument("--distance", type=float, help="camera distance, m")
    ap.add_argument("--out", help="file name without extension (default from the settings)")
    ap.add_argument("--labels", nargs="+", help="big panel labels, one per controller (e.g. 'raw reference')")
    ap.add_argument("--still", type=float, default=None, metavar="FRACTION",
                    help="also save one frame as a PNG, at this fraction of the clip (e.g. 0.8)")
    args = ap.parse_args()

    known = set(NAMES + TORQUE_NAMES) | {"PPO", "PPO residual"}
    for name in args.controllers:
        if name not in known:
            raise SystemExit(f"unknown controller {name!r}")

    runs = []
    for name in args.controllers:
        seed = (median_seed(name, args.mode, args.task, args.cost, args.speed)
                if args.tuning_seed == "median" else int(args.tuning_seed))
        ctrl = make_controller(name, args.task, args.cost, seed, args.ppo_seed, args.mode,
                               args.ppo_dir)
        if getattr(ctrl, "output", args.mode) != args.mode:   # a policy runs only on the interface it was trained on
            raise SystemExit(f"{name} was trained on the {ctrl.output} interface; use --mode {ctrl.output}")
        env, r = simulate(ctrl, args.task, args.speed, args.payload, mode=args.mode)
        runs.append((name, env, r))
    # one camera for every panel, framed on the longest (completed) reference
    longest = max((r for _, _, r in runs), key=lambda r: len(r.t))
    cam = auto_camera(longest.tcp_ref, args.azimuth, args.elevation,
                      args.distance if args.distance else (1.6 if args.wide else None))
    panels = []
    for name, env, r in runs:
        m = tracking_metrics(r)
        status = f"FAILED at {r.t[-1]:.2f} s ({r.failure_reason})" if r.failed else \
            f"RMSE {m['ee_rmse_mm']:.2f} mm, {m.get('ori_rms_deg', float('nan')):.2f} deg"
        print(f"{name}: {status}")
        frames, idx = render_rollout(env, r, args.width, args.height, args.fps, args.magnify, args.slowmo, cam)
        err_mm = 1e3 * np.linalg.norm(r.tcp - r.tcp_ref, axis=1)   # L2 position error per sample
        title = f"{name}" + (f"  (errors drawn x{args.magnify:g})" if args.magnify != 1 else "")
        tilt = tilt_deg(r)
        live = (lambda k, e=err_mm, a=tilt: f"error (L2) {e[k]:.2f} mm, tilt {a[k]:.2f} deg") if tilt is not None \
            else (lambda k, e=err_mm: f"error (L2) {e[k]:.2f} mm")
        label = args.labels[len(panels)] if args.labels and len(panels) < len(args.labels) else None
        frames = [caption(f, [title, live(k), status], label) for f, k in zip(frames, idx)]
        panels.append(frames)

    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]          # a failed run holds its last frame
    clip = [np.concatenate([p[i] for p in panels], axis=1) for i in range(n)]
    clip += [clip[-1]] * args.fps                                   # hold the end for 1 s

    out_dir = ROOT / "results" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out or "_".join([args.mode, args.task, args.cost, f"{args.speed:g}x"]
                                + [c.replace(" (feasible ref)", "-feas").replace("+", "p") for c in args.controllers]
                                + ([f"payload{args.payload:g}"] if args.payload else []))
    from PIL import Image
    if args.still is not None:
        png = out_dir / f"{stem}.png"
        Image.fromarray(clip[min(len(clip) - 1, int(args.still * (len(clip) - args.fps)))]).save(png)
        print("saved", png.relative_to(ROOT))
    gif = out_dir / f"{stem}.gif"
    images = [Image.fromarray(f) for f in clip]
    images[0].save(gif, save_all=True, append_images=images[1:], duration=int(1000 / args.fps), loop=0)
    print("saved", gif.relative_to(ROOT))
    try:
        import imageio.v2 as imageio
        mp4 = out_dir / f"{stem}.mp4"
        imageio.mimsave(mp4, clip, fps=args.fps, macro_block_size=1)
        print("saved", mp4.relative_to(ROOT))
    except Exception as exc:  # imageio-ffmpeg missing: GIF only
        print(f"(no MP4: {type(exc).__name__}; pip install imageio imageio-ffmpeg for MP4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
