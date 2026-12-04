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


def _run(tmp_path, monkeypatch, q_start=None, **params):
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
    plant = {"q": HOME_Q.copy() if q_start is None else np.asarray(q_start, float).copy(),
             "qd": np.zeros(6), "buf": [np.zeros(6)] * 4}
    moves = []
    monkeypatch.setattr(node, "move_to", lambda q_goal, **k: moves.append(np.asarray(q_goal).copy())
                        or plant.__setitem__("q", np.asarray(q_goal).copy()))
    STATE["moves"] = moves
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


def test_base_one_turn_off_runs_on_the_simulator_branch(tmp_path, monkeypatch):
    # The lab tuck pose has the base at HOME_Q + 2*pi: the node must not unwind it, and the
    # controller must see the simulator's angles (PPO observes absolute joint angles).
    start = HOME_Q + np.array([2 * np.pi, 0.0, 0.0, 0.0, 0.0, 0.0]) + 0.01
    node, switches, logs = _run(tmp_path, monkeypatch, q_start=start, dry_run=False)
    lines = node.get_logger().lines
    assert not any("ABORT" in line for line in lines), lines
    assert len(STATE["moves"]) == 1
    np.testing.assert_allclose(STATE["moves"][0], HOME_Q + [2 * np.pi, 0, 0, 0, 0, 0], atol=1e-9)
    d = np.load(logs[0])
    np.testing.assert_allclose(d["q_offset"], [2 * np.pi, 0, 0, 0, 0, 0])
    assert np.max(np.abs(d["q"] - d["q_ref"])) < 0.02            # logged in the simulator's frame


def test_live_run_refuses_a_start_far_from_the_reference(tmp_path, monkeypatch):
    far = HOME_Q + np.array([2 * np.pi, -0.27, -3.0, 0.18, 3.15, -3.13])   # roughly the lab tuck pose
    with pytest.raises(RuntimeError, match="staged move"):
        _run(tmp_path, monkeypatch, q_start=far, dry_run=False)
    assert STATE["moves"] == [] and np.allclose(STATE["cmd"], 0)


def test_dry_run_from_far_still_logs(tmp_path, monkeypatch):
    far = HOME_Q + np.array([2 * np.pi, -0.27, -3.0, 0.18, 3.15, -3.13])
    node, switches, logs = _run(tmp_path, monkeypatch, q_start=far, dry_run=True)
    assert switches == [] and STATE["moves"] == [] and len(logs) == 1
    assert any("staged move" in line for line in node.get_logger().lines)


def test_watchdog_zeros_the_arm_when_the_loop_stalls(tmp_path, monkeypatch):
    """A stalled control loop (solver, GC, hung process) must not leave the last velocity running."""
    _install_stubs()
    import pid_gravity_control.session as session
    real_step, calls = session.HardwareSession.step, {"n": 0}

    def stalling_step(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 60:
            time.sleep(0.2)            # 20 periods with no command published
        return real_step(self, *a, **k)
    monkeypatch.setattr(session.HardwareSession, "step", stalling_step)
    node, switches, logs = _run(tmp_path, monkeypatch, dry_run=False)
    lines = node.get_logger().lines
    assert any("watchdog=50 ms" in line for line in lines), lines   # default max(3 periods, 0.05 s) at 100 Hz
    assert any("WATCHDOG" in line for line in lines), lines
    assert any("ABORT" in line and "watchdog" in line for line in lines), lines
    assert np.allclose(STATE["cmd"], 0)                       # ended on zeros


def test_watchdog_threshold_is_a_parameter(tmp_path):
    _install_stubs()
    sys.modules.pop("pid_gravity_control.hardware_node", None)
    import pid_gravity_control.hardware_node as hn
    for params, expected in ((dict(rate_hz=100.0), 0.05), (dict(rate_hz=20.0), 0.15),
                             (dict(rate_hz=100.0, watchdog_s=0.2), 0.2)):
        OVERRIDES.clear()
        OVERRIDES.update(bench_root=BENCH_ROOT, log_dir=str(tmp_path), **params)
        assert hn.HardwareNode().watchdog_s == pytest.approx(expected)


def test_non_finite_command_aborts_and_never_reaches_the_arm(tmp_path, monkeypatch):
    _install_stubs()
    import pid_gravity_control.session as session
    real_step, calls = session.HardwareSession.step, {"n": 0}
    sent = []

    def nan_step(self, *a, **k):
        calls["n"] += 1
        u = real_step(self, *a, **k)
        return np.full(6, np.nan) if calls["n"] == 40 else u
    monkeypatch.setattr(session.HardwareSession, "step", nan_step)
    node, switches, logs = _run(tmp_path, monkeypatch, dry_run=False)
    lines = node.get_logger().lines
    assert any("ABORT" in line and "non-finite" in line for line in lines), lines
    assert np.all(np.isfinite(STATE["cmd"])) and np.allclose(STATE["cmd"], 0)


def test_ctrl_c_during_the_start_move_cancels_the_trajectory(tmp_path, monkeypatch):
    _install_stubs()
    sys.modules.pop("pid_gravity_control.hardware_node", None)
    import pid_gravity_control.hardware_node as hn
    OVERRIDES.clear()
    OVERRIDES.update(bench_root=BENCH_ROOT, log_dir=str(tmp_path), dry_run=False)
    node = hn.HardwareNode()
    cancelled = []
    handle = types.SimpleNamespace(accepted=True, get_result_async=lambda: "result-future",
                                   cancel_goal_async=lambda: cancelled.append(True))
    node.traj_client = types.SimpleNamespace(wait_for_server=lambda timeout_sec: True,
                                             send_goal_async=lambda goal: "goal-future")
    monkeypatch.setattr(node, "wait_for_joint_states", lambda: HOME_Q + 0.2)

    def wait(future, timeout):
        if future == "goal-future":
            return handle
        raise KeyboardInterrupt            # Ctrl-C while the arm is moving to the start
    monkeypatch.setattr(node, "_wait", wait)
    with pytest.raises(KeyboardInterrupt):
        node.move_to(HOME_Q)
    assert cancelled == [True] and node._traj_handle is None
