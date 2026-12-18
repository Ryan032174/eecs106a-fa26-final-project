"""Replay PPO, SAC and residual PPO together in one MuJoCo scene."""
import argparse
import os
from pathlib import Path
import time

from .benchmark import ROOT, activate_benchmark, read, sha

COLORS = ((0.24, 0.52, 0.96, 1), (0.98, 0.55, 0.18, 1), (0.12, 0.77, 0.51, 1))


def load_demo(path):
    import numpy as np
    demo = read(path)
    arrays = []
    for entry in demo["models"]:
        source = ROOT / entry["rollout"]
        if entry.get("rollout_sha256") and sha(source) != entry["rollout_sha256"]:
            raise ValueError(f"rollout checksum mismatch: {source}")
        with np.load(source, allow_pickle=False) as archive:
            arrays.append({key: archive[key] for key in archive.files})
    if len(arrays) != 3:
        raise ValueError("the comparison requires exactly three rollouts")
    for data in arrays[1:]:
        if not np.array_equal(data["t"], arrays[0]["t"]) or not np.array_equal(data["q_ref"], arrays[0]["q_ref"]):
            raise ValueError("rollouts must have the same complete reference and sample clock")
    return demo, arrays


def build_scene(arrays):
    import mujoco
    import numpy as np
    from ur7e_bench.model import _build_xml, NOMINAL, MODEL_DIR, JOINT_NAMES
    scene = mujoco.MjSpec.from_string('''<mujoco model="PPO SAC Residual PPO">
      <option timestep="0.001" integrator="implicitfast"/>
      <visual><global offwidth="1400" offheight="700" fovy="32"/><map zfar="20"/>
      <headlight ambient="0.55 0.55 0.55" diffuse="0.7 0.7 0.7"/></visual>
      <worldbody><light pos="0 -1 4" diffuse="0.7 0.7 0.7"/>
      <geom name="floor" type="plane" size="6 6 .1" rgba=".16 .18 .22 1"/></worldbody>
      </mujoco>''')
    offsets = [np.array([x, 0.0, 0.0]) for x in (1.2, 0.0, -1.2)]
    for index, offset in enumerate(offsets):
        arm = mujoco.MjSpec.from_string(_build_xml(NOMINAL))
        arm.compiler.meshdir = str(MODEL_DIR.parent)
        scene.attach(arm, prefix=f"arm{index}/", frame=scene.worldbody.add_frame(pos=offset))
    model = scene.compile()
    data = mujoco.MjData(model)
    addresses = [[int(model.joint(f"arm{i}/{name}").qposadr[0]) for name in JOINT_NAMES] for i in range(3)]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, float(arrays[0]["tcp_ref"][:, 1].mean()) / 2, 0.35]
    camera.distance, camera.azimuth, camera.elevation = 3.2, 90, -18
    paths = []
    for index, (rollout, offset) in enumerate(zip(arrays, offsets)):
        for key, color in (("tcp_ref", (0.5, 0.95, 1, 0.9)), ("tcp", COLORS[index])):
            sample = np.linspace(0, len(rollout[key]) - 1, 100).astype(int)
            for point in rollout[key][sample] + offset:
                geom = mujoco.MjvGeom()
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.0025),
                                   point, np.eye(3).ravel(), np.array(color))
                paths.append(geom)
    return model, data, camera, addresses, paths


def set_frame(model, data, arrays, addresses, seconds):
    import mujoco
    import numpy as np
    sample = min(int(np.searchsorted(arrays[0]["t"], seconds)), len(arrays[0]["t"]) - 1)
    for rollout, indices in zip(arrays, addresses):
        data.qpos[indices] = rollout["q"][sample]
        data.qvel[indices] = rollout["qd"][sample]
    data.time = float(arrays[0]["t"][sample])
    mujoco.mj_forward(model, data)
    return sample


def record(demo, arrays, output, preview, *, fps=10):
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    model, data, camera, addresses, paths = build_scene(arrays)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 21)
    except OSError:
        font = title_font = ImageFont.load_default()
    frames = []
    duration = float(arrays[0]["t"][-1])
    times = np.linspace(0, duration, max(2, round(duration * fps)))
    with mujoco.Renderer(model, height=640, width=1200) as renderer:
        for frame_index, seconds in enumerate(times):
            sample = set_frame(model, data, arrays, addresses, seconds)
            renderer.update_scene(data, camera=camera)
            for geom in paths:
                mujoco.mjv_initGeom(renderer.scene.geoms[renderer.scene.ngeom], geom.type, geom.size,
                                   geom.pos, geom.mat.ravel(), geom.rgba)
                renderer.scene.ngeom += 1
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 1200, 140), fill="#10151e")
            draw.text((22, 10), f"Figure eight | matched held-out plant | {demo['protocol']['demo_speed']:g}x | t = {seconds:5.2f} s", font=title_font, fill="white")
            draw.text((22, 40), "Synchronized replay of independent closed-loop tests | cyan = target | actual error scale", font=font, fill="#c5cad4")
            for index, entry in enumerate(demo["models"]):
                x = 22 + index * 400
                color = tuple(int(c * 255) for c in COLORS[index][:3])
                error = 1000 * np.linalg.norm(arrays[index]["tcp"][sample] - arrays[index]["tcp_ref"][sample])
                draw.text((x, 71), f"{entry['label']} | {entry['selected_transitions']/1e3:g}k checkpoint", font=title_font, fill=color)
                draw.text((x, 103), f"error {error:.2f} mm | RMSE {entry['metrics']['ee_rmse_mm']:.2f} mm", font=font, fill="white")
            if frame_index == len(times) // 2:
                preview.parent.mkdir(parents=True, exist_ok=True)
                frame.save(preview)
            frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0, optimize=False)
    print(f"Saved {output} ({len(frames)} frames) and {preview}", flush=True)


def show(demo, arrays, port):
    import mujoco
    import numpy as np
    from unittest.mock import patch
    from mujoco.studio import launch_thread, messages, plugin, viewer_protocol, web_viewer
    from mujoco.studio.web import web_server
    from mujoco.studio.dear_imgui import dear_imgui as imgui
    model, data, camera, addresses, paths = build_scene(arrays)
    set_frame(model, data, arrays, addresses, 0)

    class Overlay(plugin.ViewerPlugin):
        @messages.handler
        def model_ready(self, event: messages.PostModelEvent):
            self.viewer.extra_geoms.clear()
            self.viewer.extra_geoms.extend(paths)

        @messages.handler
        def gui(self, event: messages.BuildGuiEvent):
            visible = imgui.Begin("PPO | SAC | Residual PPO")
            if visible:
                imgui.TextUnformatted(f"Figure eight {demo['protocol']['demo_speed']:g}x | t = {self.viewer.data.time:.2f} s")
                imgui.TextUnformatted("Left: PPO. Center: SAC. Right: residual PPO.")
                imgui.TextUnformatted("Same plant, reference and noise. Independent closed-loop rollouts.")
                imgui.TextUnformatted("Synchronized replay; cyan target, colored actual TCP paths.")
                sample = min(int(np.searchsorted(arrays[0]["t"], self.viewer.data.time)), len(arrays[0]["t"]) - 1)
                for entry, rollout in zip(demo["models"], arrays):
                    error = 1000 * np.linalg.norm(rollout["tcp"][sample] - rollout["tcp_ref"][sample])
                    imgui.TextUnformatted(f"{entry['label']}: error {error:.2f} mm | total RMSE {entry['metrics']['ee_rmse_mm']:.2f} mm")
                imgui.TextUnformatted("Mouse: orbit / zoom. Close or Ctrl+C to stop.")
            imgui.End()

    config = viewer_protocol.ViewerConfig(title="Figure eight: PPO, SAC, residual PPO", gfx="web", http_port=port)
    bind = web_server.bind_public_socket

    def target(endpoint):
        with patch.object(web_server, "bind_public_socket", side_effect=lambda host, p: bind("127.0.0.1", p)):
            viewer = web_viewer.WebViewer(config, endpoint, plugins=[Overlay()], camera=camera)
            viewer_protocol.run_viewer_loop(viewer)

    print(f"Open http://localhost:{port}/", flush=True)
    with launch_thread.launch_thread(target) as handle:
        handle.set_model(model, data=data)
        started = time.perf_counter()
        while handle.is_running():
            seconds = (time.perf_counter() - started) % float(arrays[0]["t"][-1])
            set_frame(model, data, arrays, addresses, seconds)
            handle.sync(model, data)
            time.sleep(1 / 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/rl_summary")
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--record", action="store_true", help="save an animated GIF and preview, then exit")
    parser.add_argument("--output", type=Path, default=ROOT / "results/videos/rl_figure8_comparison.gif")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    demo, arrays = load_demo(args.results / "demo.json")
    activate_benchmark(args.benchmark_root or ROOT / demo["protocol"]["benchmark_root"])
    if args.record:
        record(demo, arrays, args.output, args.results / "figure8_three_models.png")
    else:
        show(demo, arrays, args.port)


if __name__ == "__main__":
    main()
