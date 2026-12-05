"""Step test with ROS replaced by stubs: a simulated servo with a slider gain answers on /joint_states."""
import sys
import threading
import time

import numpy as np
import pytest

from test_hardware_node_stubbed import (BENCH_ROOT, HAVE_ROS, HOME_Q, JOINTS, OVERRIDES, STATE, _Msg,
                                        _install_stubs)

pytestmark = pytest.mark.skipif(HAVE_ROS, reason="real ROS present; test on the robot instead")


def _run(tmp_path, monkeypatch, slider=0.4, **params):
    _install_stubs()
    for m in ("pid_gravity_control.hardware_node", "pid_gravity_control.step_test"):
        sys.modules.pop(m, None)
    import pid_gravity_control.step_test as st

    OVERRIDES.clear()
    OVERRIDES.update(bench_root=BENCH_ROOT, log_dir=str(tmp_path), **params)
    STATE.clear()
    STATE["cmd"] = np.zeros(6)
    switches = []
    monkeypatch.setattr(st, "switch_controllers", lambda a, d, log: switches.append((d, a)) or True)
    node = st.StepTestNode()
    plant = {"q": HOME_Q.copy(), "qd": np.zeros(6), "buf": [np.zeros(6)] * 4}
    stop = threading.Event()

    def robot():
        names = list(reversed(JOINTS)) + ["gripper"]
        order = [JOINTS.index(n) for n in names[:-1]]
        while not stop.is_set():
            for _ in range(2):
                plant["buf"].append(slider * STATE["cmd"].copy())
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
    return node, switches, list(tmp_path.glob("*.npz")), plant


def test_step_test_live_measures_the_slider_gain_and_returns(tmp_path, monkeypatch):
    node, switches, logs, plant = _run(tmp_path, monkeypatch, slider=0.4, dry_run=False, step_joint=2,
                                       step_amp=0.1, slider_value=0.4)
    lines = node.get_logger().lines
    assert switches == [("scaled_joint_trajectory_controller", "forward_velocity_controller")]
    assert not any("ABORT" in line for line in lines), lines
    assert np.allclose(STATE["cmd"], 0)                       # zeros at the end
    d = np.load(logs[0])
    on = np.abs(d["cmd"][:, 2]) > 0
    assert 0.33 < np.median(d["qd"][on, 2] / d["cmd"][on, 2]) < 0.41     # gain ~ slider (with lag)
    assert np.max(np.abs(d["q"] - HOME_Q)) < 0.06                         # 0.1 rad/s x 0.4 x 1 s
    assert np.allclose(d["cmd"][:, [0, 1, 3, 4, 5]], 0)                   # only the chosen joint


def test_step_test_dry_run_sends_nothing(tmp_path, monkeypatch):
    node, switches, logs, plant = _run(tmp_path, monkeypatch, dry_run=True)
    assert switches == [] and np.allclose(STATE["cmd"], 0) and len(logs) == 1


@pytest.mark.parametrize("bad", [dict(step_amp=0.5), dict(step_amp=-0.1), dict(step_joint=7)])
def test_step_test_refuses_unsafe_parameters(tmp_path, monkeypatch, bad):
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, dry_run=False, **bad)
