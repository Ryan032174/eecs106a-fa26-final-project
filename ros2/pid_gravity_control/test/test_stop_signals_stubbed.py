"""Stop paths of the shared entry point (run_main) with ROS replaced by stubs: Ctrl-C, kill and a closed
terminal must all send zeros, save the log and switch controllers back; Ctrl-Z must not suspend the node;
the executor thread must be stopped before ROS shuts down. Skipped when real rclpy is importable.

    cd ros2/pid_gravity_control && UR7E_BENCH_ROOT=../.. python3 -m pytest test -q
"""
import os
import signal
import sys
import threading
import time

import numpy as np
import pytest

import test_hardware_node_stubbed as base

pytestmark = pytest.mark.skipif(base.HAVE_ROS, reason="real ROS present; test on the robot instead")
SIGNALS = [getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP", "SIGTSTP") if hasattr(signal, n)]


class _Executor:
    def __init__(self):
        self.stopped = threading.Event()
        self.spun = False

    def add_node(self, node):
        pass

    def spin(self):
        self.spun = True
        self.stopped.wait()

    def shutdown(self):
        self.stopped.set()


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """run_main(HardwareNode) on the quintic test reference, against the 1 kHz stub servo of the node tests.
    Yields a runner: run(signals_at=[(seconds, signal), ...]) -> (node, switches, logs, executor)."""
    saved = {s: signal.getsignal(s) for s in SIGNALS}
    base._install_stubs()
    sys.modules.pop("pid_gravity_control.hardware_node", None)
    import pid_gravity_control.hardware_node as hn

    def run(signals_at=(), **params):
        base.OVERRIDES.clear()
        base.OVERRIDES.update(bench_root=base.BENCH_ROOT, log_dir=str(tmp_path), dry_run=False, **params)
        base.STATE.clear()
        base.STATE["cmd"] = np.zeros(6)
        switches, made = [], {}
        monkeypatch.setattr(hn, "switch_controllers", lambda a, d, log: switches.append((d, a)) or True)
        executor = _Executor()
        monkeypatch.setattr(hn, "MultiThreadedExecutor", lambda: executor)
        plant = {"q": base.HOME_Q.copy(), "qd": np.zeros(6)}

        class Node(hn.HardwareNode):
            def __init__(self):
                super().__init__()
                made["node"] = self
                self.build_reference = lambda: base._Ref(T=3.0)
                self.move_to = lambda q_goal, **k: plant.__setitem__("q", np.asarray(q_goal).copy())

        stop = threading.Event()

        def robot():   # first-order velocity servo, joint states at 500 Hz, then the signals
            t0, pending = time.perf_counter(), sorted(signals_at)
            while not stop.is_set():
                plant["qd"] = plant["qd"] + 0.002 * 50.0 * (base.STATE["cmd"] - plant["qd"])
                plant["q"] = plant["q"] + 0.002 * plant["qd"]
                cb = base.STATE.get("js_cb")
                if cb:
                    cb(base._Msg(name=list(base.JOINTS), position=list(plant["q"]), velocity=list(plant["qd"])))
                while pending and time.perf_counter() - t0 >= pending[0][0]:
                    os.kill(os.getpid(), pending.pop(0)[1])
                time.sleep(0.002)

        th = threading.Thread(target=robot, daemon=True)
        th.start()
        try:
            hn.run_main(Node)
        finally:
            stop.set()
            th.join()
        return made["node"], switches, list(tmp_path.glob("*.npz")), executor

    try:
        yield run
    finally:
        for s, h in saved.items():
            signal.signal(s, h)


def _check_clean_stop(node, switches, logs, executor, completed):
    lines = node.get_logger().lines
    assert switches == [("scaled_joint_trajectory_controller", "forward_velocity_controller"),
                        ("forward_velocity_controller", "scaled_joint_trajectory_controller")], switches
    assert np.allclose(base.STATE["cmd"], 0)                     # last command sent: zeros
    assert len(logs) == 1                                        # log saved
    assert executor.spun and executor.stopped.is_set()           # executor stopped before ROS shutdown
    assert any("Run complete" in line for line in lines) == completed, lines
    return lines


@pytest.mark.parametrize("sig", [s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None),
                                             signal.SIGINT) if s is not None])
def test_kill_or_closed_terminal_stops_like_ctrl_c(stubbed, sig):
    node, switches, logs, executor = stubbed(signals_at=[(1.0, sig)])
    lines = _check_clean_stop(node, switches, logs, executor, completed=False)
    assert any("Interrupted" in line and signal.Signals(sig).name in line for line in lines), lines
    d = np.load(logs[0])
    assert 0.5 < d["t"][-1] < 2.5                                # stopped mid-run, not at the end


def test_second_signal_does_not_cut_the_cleanup_short(stubbed, monkeypatch):
    import pid_gravity_control.hardware_node as hn
    real_send_zero = hn.HardwareNode.send_zero

    def slow_send_zero(self, repeats=5):     # a second Ctrl-C lands while zeros are being sent
        if not getattr(self, "_poked", False):
            self._poked = True
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.05)
        real_send_zero(self, repeats)
    monkeypatch.setattr(hn.HardwareNode, "send_zero", slow_send_zero)
    node, switches, logs, executor = stubbed(signals_at=[(1.0, signal.SIGTERM)])
    _check_clean_stop(node, switches, logs, executor, completed=False)


@pytest.mark.skipif(not hasattr(signal, "SIGTSTP"), reason="no job control on this platform")
def test_ctrl_z_is_ignored_and_the_run_completes(stubbed):
    node, switches, logs, executor = stubbed(signals_at=[(1.0, signal.SIGTSTP)])
    lines = _check_clean_stop(node, switches, logs, executor, completed=True)
    assert any("Ctrl-Z ignored" in line for line in lines), lines
