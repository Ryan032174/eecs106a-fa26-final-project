"""Tuck demo: MPC, PID+g and PPO tracking the figure-8 around the lab tuck pose, side by side.

On the lab arm every figure-8 run so far needed a TA-supervised staged move from the tuck pose
(where the arm rests) to HOME_Q. Task "figure8_tuck" (references.figure_eight_tuck) is the same
figure-8 (size, timing, tool-down orientation) centred on the TCP at the tuck pose
(model.TUCK_Q), so it starts where the arm already is.

This script rehearses the three controllers on that task through the hardware node's exact code
path (scripts/hw_rehearse.py: the node's make_controller, its HardwareSession safety layer and
loop rate, its hardware_metrics), prints one line each, writes results/tuck_demo/summary_<settings>.json and
renders one side-by-side clip (results/videos/tuck_demo_<settings>.mp4) with the reference path
(green) and the tool's path (red). --compare-home also rehearses the usual HOME_Q figure-8 so the
change from moving the task is visible per controller (PPO observes absolute joint angles and
was trained only around HOME_Q, so at tuck it is outside its training distribution).
--slider (default 0.6, as on Dec 4) multiplies every command reaching the simulated arm, as the
pendant slider does on the real one (step tests: measured speed / command = slider).

    python scripts/tuck_demo.py --policy-file hardware/ppo_tracking_figure8_position_seed0.npz
    python scripts/tuck_demo.py --speed 0.15 --slider 0.4 --compare-home --magnify 20 --policy-file <npz>
    python scripts/tuck_demo.py --no-video --policy-file <npz>      # numbers only

The same runs on the arm: docs/TUCK_DEMO.md (hardware_node with -p task:=figure8_tuck).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hw_rehearse import rehearse  # noqa: E402

TASK = "figure8_tuck"
DEFAULT_PID_GAINS = ROOT / "results" / "hardware_variants" / "pidg_ki_quarter.json"
DEFAULT_GAINS = ROOT / "results" / "tuned_gains_velocity_dr.json"
DEFAULT_POLICY = ROOT / "hardware" / "ppo_tracking_figure8_position_seed0.npz"


def lineup(args):
    """(label, node controller name, gains_file, policy_file) for the three demo controllers."""
    return [("MPC (feasible ref)", "MPC (feasible ref)", str(args.gains_file), ""),
            ("PID+g", "PID+g", str(args.pid_gains_file), ""),
            ("PPO", "PPO", "", str(args.policy_file))]


def _rel(path: str) -> str:
    """Repo-relative path for the summary (no machine-specific absolute paths in results/)."""
    if not path:
        return ""
    try:
        return pathlib.Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return pathlib.Path(path).name


def tcp_path(q):
    """Nominal-model TCP positions of logged joint angles (what hardware_metrics scores)."""
    import mujoco

    from ur7e_bench.model import NOMINAL, build_model
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    sid = m.site("tcp").id
    out = np.empty((len(q), 3))
    for k, qk in enumerate(q):
        d.qpos[:] = qk
        mujoco.mj_kinematics(m, d)
        out[k] = d.site_xpos[sid]
    return out


def render_panel(label, run, cam, width, height, fps, magnify):
    """Frames of one rehearsed run: the logged joint angles replayed on the nominal model."""
    import mujoco

    from record import caption
    from ur7e_bench.model import NOMINAL, build_model
    from view import ACT_RGBA, REF_RGBA, add_floor, add_path, path_segments

    data, ref = run["data"], run["ref"]
    t, q = np.asarray(data["t"]), np.asarray(data["q"])
    keep = t <= ref.duration + 1e-9
    t, q = t[keep], q[keep]
    tcp = tcp_path(q)
    tcp_ref = np.array([ref.p[ref.index(tk)] for tk in t])
    err_mm = 1e3 * np.linalg.norm(tcp - tcp_ref, axis=1)
    drawn = tcp_ref + magnify * (tcp - tcp_ref)
    ref_segs, act_segs = path_segments(ref.p), path_segments(drawn)
    model = build_model(NOMINAL)
    mdata = mujoco.MjData(model)
    stride = max(1, int(round(1.0 / (fps * float(np.median(np.diff(t)))))))
    status = (f"STOPPED by the node at {float(data['t'][-1]):.1f} s ({run['aborted'].split('>')[0].strip()})"
              if run["aborted"] else
              f"RMSE {run['ee_rmse_mm']:.2f} mm, peak {run['ee_peak_mm']:.2f} mm")
    title = label + (f"  (errors drawn x{magnify:g})" if magnify != 1 else "")
    frames = []
    with mujoco.Renderer(model, height, width) as renderer:
        for k in range(0, len(t), stride):
            mdata.qpos[:] = q[k]
            mujoco.mj_forward(model, mdata)
            renderer.update_scene(mdata, camera=cam)
            scn = renderer.scene
            add_floor(scn)
            add_path(scn, ref_segs, REF_RGBA)
            add_path(scn, act_segs[: max(1, int(len(act_segs) * k / len(t)))], ACT_RGBA)
            frames.append(caption(renderer.render().copy(),
                                  [title, f"t {t[k]:5.1f} s   error (L2) {err_mm[k]:.2f} mm", status]))
    return frames


def save_clip(panels, fps, stem):
    from PIL import Image

    n = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (n - len(p)) for p in panels]        # an aborted run holds its last frame
    clip = [np.concatenate([p[i] for p in panels], axis=1) for i in range(n)]
    clip += [clip[-1]] * fps                                     # hold the end for 1 s
    out_dir = ROOT / "results" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    try:
        import imageio.v2 as imageio
        mp4 = out_dir / f"{stem}.mp4"
        imageio.mimsave(mp4, clip, fps=fps, macro_block_size=1)
        saved.append(mp4)
    except Exception as exc:  # noqa: BLE001 - imageio-ffmpeg missing: GIF only
        print(f"(no MP4: {type(exc).__name__}; pip install imageio imageio-ffmpeg)")
        gif = out_dir / f"{stem}.gif"
        images = [Image.fromarray(f[::2, ::2]) for f in clip[::2]]
        images[0].save(gif, save_all=True, append_images=images[1:], duration=int(2000 / fps), loop=0)
        saved.append(gif)
    for path in saved:
        print("saved", path.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--speed", type=float, default=0.15, help="reference speed (the lab used 0.1-0.15)")
    ap.add_argument("--gains-file", type=pathlib.Path, default=DEFAULT_GAINS, help="MPC (feasible ref) gains")
    ap.add_argument("--pid-gains-file", type=pathlib.Path, default=DEFAULT_PID_GAINS,
                    help="PID+g gains (default: quarter Ki, the variant that ran on the arm on Dec 4)")
    ap.add_argument("--policy-file", type=pathlib.Path, default=DEFAULT_POLICY, help="exported PPO .npz")
    ap.add_argument("--rate-hz", type=float, default=100.0, help="node loop rate")
    ap.add_argument("--a-max", type=float, default=3.0, help="node command rate limit, rad/s^2")
    ap.add_argument("--slider", type=float, default=0.6,
                    help="pendant speed slider fraction the twin assumes (Dec 4 runs: 0.6; scales every command)")
    ap.add_argument("--error-abort", type=float, default=0.15,
                    help="joint tracking-error abort, rad (the node's 0.15; raise it only to watch a run the node would stop)")
    ap.add_argument("--compare-home", action="store_true", help="also rehearse the HOME_Q figure-8")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--magnify", type=float, default=1.0, help="draw the tool path this many times further off")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    tasks = [TASK] + (["figure8"] if args.compare_home else [])
    runs, rows = {}, []
    print(f"tuck demo: rehearsal at {args.speed}x, slider {args.slider:g}, node loop {args.rate_hz:.0f} Hz, "
          f"a_max {args.a_max} (L2 TCP error)")
    for task in tasks:
        for label, name, gains, policy in lineup(args):
            if policy and not pathlib.Path(policy).is_file():
                print(f"{label:20s} {task:13s} skipped: {policy} not found (scripts/export_policy.py)")
                continue
            r = rehearse(name, gains_file=gains, policy_file=policy, task=task, speed=args.speed,
                         rate_hz=args.rate_hz, a_max=args.a_max, quiet=True, slider=args.slider,
                         error_abort=args.error_abort)
            runs[(task, label)] = r
            status = f"ABORTED ({r['aborted']})" if r["aborted"] else "ok"
            print(f"{label:20s} {task:13s} {status}: RMSE {r['ee_rmse_mm']:.2f} mm, peak {r['ee_peak_mm']:.2f} mm, "
                  f"tilt {r['ori_rms_deg']:.2f} deg, max |cmd| {r['max_cmd']:.2f} rad/s, "
                  f"compute p99 {r['compute_ms_p99']:.2f} ms")
            rows.append({k: v for k, v in r.items() if k not in ("data", "ref")}
                        | dict(label=label, task=task, gains_file=_rel(gains), policy_file=_rel(policy)))
    tag = f"{args.speed:g}x_slider{args.slider:g}" + ("" if args.error_abort == 0.15 else f"_abort{args.error_abort:g}")
    out = ROOT / "results" / "tuck_demo" / f"summary_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(speed=args.speed, slider=args.slider, error_abort=args.error_abort, rate_hz=args.rate_hz, a_max=args.a_max,
                                   rows=rows), indent=1), encoding="utf-8")
    print("saved", out.relative_to(ROOT))

    if args.no_video:
        return 0
    from record import auto_camera
    tuck = [(label, r) for (task, label), r in runs.items() if task == TASK]
    if not tuck:
        return 1
    cam = auto_camera(tuck[0][1]["ref"].p)
    panels = [render_panel(label, r, cam, args.width, args.height, args.fps, args.magnify) for label, r in tuck]
    save_clip(panels, args.fps, f"tuck_demo_{tag}" + (f"_mag{args.magnify:g}" if args.magnify != 1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
