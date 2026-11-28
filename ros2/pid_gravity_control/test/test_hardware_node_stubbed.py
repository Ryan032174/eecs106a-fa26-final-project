"""End-to-end test of hardware_node with ROS replaced by stubs (no robot, no ROS).

A simulated velocity servo answers on /joint_states with whatever the node
publishes, so the real loop, timing, safety layer, controller switching and
logging all run. Skipped when real rclpy is importable (i.e. on the lab PC).

    cd ros2/pid_gravity_control && UR7E_BENCH_ROOT=../.. python3 -m pytest test -q
"""
import os
import pathlib
import sys
import threading
import time
import types

import numpy as np
import pytest

try:
    import rclpy  # noqa: F401
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False

pytestmark = pytest.mark.skipif(HAVE_ROS, reason="real ROS present; test on the robot instead")
BENCH_ROOT = os.environ.get("UR7E_BENCH_ROOT", str(pathlib.Path(__file__).resolve().parents[3]))
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME_Q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
OVERRIDES, STATE = {}, {}


class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Logger:
    def __init__(self):
        self.lines = []

    def _log(self, m):
        self.lines.append(str(m))

    info = warn = warning = error = _log


class _Node:
    def __init__(self, name):
        self._logger = _Logger()

    def declare_parameter(self, name, default):
        return types.SimpleNamespace(value=OVERRIDES.get(name, default))

    def get_logger(self):
        return self._logger

    def create_subscription(self, typ, topic, cb, depth):
        STATE["js_cb"] = cb

    def create_publisher(self, typ, topic, depth):
        STATE["topic"] = topic
        return types.SimpleNamespace(publish=lambda msg: STATE.__setitem__("cmd", np.asarray(msg.data)))

    def destroy_node(self):
        pass


def _install_stubs():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    mod("rclpy", init=lambda **k: None, ok=lambda: True, shutdown=lambda: None)
    mod("rclpy.node", Node=_Node)
    mod("rclpy.action", ActionClient=lambda *a, **k: None)
    mod("rclpy.executors", MultiThreadedExecutor=lambda: None)
    mod("rclpy.signals", SignalHandlerOptions=types.SimpleNamespace(NO=0))
    for pkg, attrs in {"builtin_interfaces.msg": dict(Duration=_Msg),
                       "control_msgs.action": dict(FollowJointTrajectory=types.SimpleNamespace(Goal=_Msg)),
                       "sensor_msgs.msg": dict(JointState=_Msg), "std_msgs.msg": dict(Float64MultiArray=_Msg),
                       "trajectory_msgs.msg": dict(JointTrajectory=_Msg, JointTrajectoryPoint=_Msg)}.items():
        mod(pkg.split(".")[0])
        mod(pkg, **attrs)


class _Ref:
    """Rest-to-rest quintic on every joint, with the Reference interface the controllers use."""

    def __init__(self, dq=0.15, T=2.0, dt=0.001):
        self.t = np.arange(0.0, T + dt / 2, dt)
        s = np.clip(self.t / T, 0, 1)
        sh, sd, sdd = 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4) / T, \
            (60 * s - 180 * s**2 + 120 * s**3) / T**2
        delta = dq * np.array([1, -1, 1, 1, -1, 1.0])
        self.q = HOME_Q + np.outer(sh, delta)
        self.qd, self.qdd = np.outer(sd, delta), np.outer(sdd, delta)
        self.p, self.R, self.name = np.zeros((len(self.t), 3)), np.eye(3), "test_quintic"

    @property
    def duration(self):
        return float(self.t[-1])

    def index(self, t):
        return int(np.clip(round(t / 0.001), 0, len(self.t) - 1))

    def at(self, t):
        i = self.index(t)
        return self.q[i], self.qd[i], self.qdd[i]


def _run(tmp_path, monkeypatch, **params):
    _install_stubs()
    sys.modules.pop("pid_gravity_control.hardware_node", None)
    import pid_gravity_control.hardware_node as hn

    OVERRIDES.clear()
    OVERRIDES.update(bench_root=BENCH_ROOT, log_dir=str(tmp_path), **params)
    STATE.clear()
    STATE["cmd"] = np.zeros(6)
    switches = []
    monkeypatch.setattr(hn, "switch_controllers", lambda a, d, log: switches.append((d, a)) or True)
    node = hn.HardwareNode()
    monkeypatch.setattr(node, "build_reference", lambda: _Ref())
    plant = {"q": HOME_Q.copy(), "qd": np.zeros(6), "buf": [np.zeros(6)] * 4}
    monkeypatch.setattr(node, "move_to", lambda q_goal, **k: plant.__setitem__("q", np.asarray(q_goal).copy()))
    stop = threading.Event()

    def robot():  # 1 kHz servo: 4 ms delay, 50 rad/s bandwidth (the env's placeholders)
        names = list(reversed(JOINTS)) + ["gripper"]
        order = [JOINTS.index(n) for n in names[:-1]]
        while not stop.is_set():
            for _ in range(2):
                plant["buf"].append(STATE["cmd"].copy())
                u = plant["buf"].pop(0)
                plant["qd"] = plant["qd"] + 0.001 * np.clip(50.0 * (u - plant["qd"]), -40, 40)
                plant["q"] = plant["q"] + 0.001 * plant["qd"]
            STATE["js_cb"](_Msg(name=names, position=list(plant["q"][order]) + [0.0],
                                velocity=list(plant["qd"][order]) + [0.0]))
            time.sleep(0.002)

    th = threading.Thread(target=robot, daemon=True)
    th.start()
    try:
        node.run()
    finally:
        stop.set()
        th.join()
    return node, switches, list(tmp_path.glob("*.npz"))


def test_live_pid_gravity_run(tmp_path, monkeypatch):
    node, switches, logs = _run(tmp_path, monkeypatch, dry_run=False)
    lines = node.get_logger().lines
    assert switches == [("scaled_joint_trajectory_controller", "forward_velocity_controller")]
    assert STATE["topic"] == "/forward_velocity_controller/commands"
    assert not any("ABORT" in line for line in lines), lines
    d = np.load(logs[0])
    assert np.max(np.abs(d["q"] - d["q_ref"])) < 0.02
    assert np.max(np.abs(d["cmd"])) <= 1.0 + 1e-9  # shared Lab 7 speed cap


def test_dry_run_publishes_nothing(tmp_path, monkeypatch):
    node, switches, logs = _run(tmp_path, monkeypatch, dry_run=True)
    assert switches == [] and np.allclose(STATE["cmd"], 0) and len(logs) == 1
