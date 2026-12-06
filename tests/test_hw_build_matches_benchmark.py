"""The hardware node must build the same controllers as the simulation benchmark."""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2" / "pid_gravity_control"))

from pid_gravity_control.build import make_controller as node_make  # noqa: E402
from ur7e_bench.controllers.factory import make_controller as factory_make  # noqa: E402
from ur7e_bench.controllers.limiter import Limited  # noqa: E402
from ur7e_bench.env import UREnv  # noqa: E402
from ur7e_bench.references import TASKS  # noqa: E402

GAINS = ROOT / "results" / "tuned_gains_velocity_dr.json"


class _Log:
    def info(self, msg): pass
    def warn(self, msg): pass
    warning = warn


@pytest.mark.parametrize("name", ["PID+g", "VelPID+FF"])
def test_node_builds_the_limited_benchmark_controller_from_tuned_gains(name):
    tuned = json.loads(GAINS.read_text())["controllers"].get(name)
    if not tuned:
        pytest.skip(f"{name} not in {GAINS.name}")
    rate = 100.0
    node = node_make(name, str(GAINS), 0, {}, rate, _Log())
    assert isinstance(node, Limited), f"{name} on the node must have the shared ServoLimiter"
    params = dict(next(r for r in tuned if r["seed"] == 0)["best_params"])
    params["rate_hz"] = rate
    bench = factory_make(name, params)
    ref = TASKS["figure8"](speed=0.25)
    node.reset(ref)
    bench.reset(ref)
    env = UREnv(mode="velocity", sensor_noise_std=0.0, seed=0)
    obs = env.reset(ref.q[0])
    for _ in range(50):
        u_node, u_bench = node.act(obs, ref), bench.act(obs, ref)
        np.testing.assert_allclose(u_node, u_bench, rtol=0, atol=1e-12)
        for _ in range(5):
            env._stream_step(u_bench)
        obs = env._obs()


def test_pid_g_without_tuned_gains_keeps_the_ros_parameter_path():
    pid = dict(kp=10.0, ki=5.0, kd=0.0, i_limit=0.3, alpha=1.0)
    ctrl = node_make("PID+g", "", 0, pid, 100.0, _Log())
    assert not isinstance(ctrl, Limited)


def test_branch_offsets_remove_whole_turns_only():
    from pid_gravity_control.build import branch_offsets
    home = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    off, dist = branch_offsets(home + [2 * np.pi, 0, 0, 0, 0, 0.05], home)
    np.testing.assert_allclose(off, [2 * np.pi, 0, 0, 0, 0, 0])
    assert dist == pytest.approx(0.05)
    off, dist = branch_offsets(home + [0, 0, 0, 0, np.pi - 0.02, 0], home)   # half a turn is not a turn
    assert not off.any() and dist == pytest.approx(np.pi - 0.02)


def test_branch_offsets_at_the_lab_tuck_pose():
    """Dec 3, r2d2: at the tuck pose the elbow is about pi from HOME_Q's elbow, round() flipped it
    by -1 turn and the dry run aborted with 'joint outside the allowed box'. Only the base is on
    another branch there; the elbow (+-pi on the UR) and wrist 2 (about pi away) stay as read."""
    from pid_gravity_control.build import branch_offsets
    from pid_gravity_control.session import JOINT_HIGH, JOINT_LOW
    home = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    tuck = np.array([4.73, -1.84, -1.43, -1.40, 1.58, -3.13])      # lab tuck (Nov 29 logs)
    for elbow in (-1.43, home[2] - np.pi + 0.01, home[2] - np.pi - 0.01, -np.pi + 0.01):   # all within +-pi
        q = tuck.copy()
        q[2] = elbow
        off, _ = branch_offsets(q, home)
        np.testing.assert_allclose(off, [2 * np.pi, 0, 0, 0, 0, 0])
        assert np.all(q - off >= JOINT_LOW) and np.all(q - off <= JOINT_HIGH)
    off, _ = branch_offsets(home + [0, 2 * np.pi, -0.1, 0, 0, 0], home)    # elbow never shifted
    np.testing.assert_allclose(off, [0, 2 * np.pi, 0, 0, 0, 0])
    q = home.copy()
    q[2] += 2 * np.pi - 0.05            # even a near-whole-turn elbow reading is left alone
    off, _ = branch_offsets(q, home)
    assert off[2] == 0.0


def test_figure8_tuck_starts_where_the_arm_rests():
    """The tuck demo task starts at the lab tuck reading itself: no whole-turn offset, zero distance
    to the start (well inside start_tolerance, so no staged move), and the whole reference stays in
    the node's joint box."""
    from pid_gravity_control.build import branch_offsets
    from pid_gravity_control.session import JOINT_HIGH, JOINT_LOW
    from ur7e_bench.model import TUCK_Q
    ref = TASKS["figure8_tuck"](speed=0.15)
    off, dist = branch_offsets(TUCK_Q, ref.q[0])
    assert not off.any() and dist < 1e-9
    reading = np.array([4.723, -1.845, -1.422, -1.393, 1.579, -3.133])      # Nov 29 tuck reading
    off, dist = branch_offsets(reading, ref.q[0])
    assert not off.any() and dist < 0.02
    assert np.all(ref.q >= JOINT_LOW) and np.all(ref.q <= JOINT_HIGH)


@pytest.mark.parametrize("name", ["MPC", "NMPC"])
def test_plain_mpc_is_blocked_on_the_node(name):
    with pytest.raises(ValueError, match="feasible ref"):
        node_make(name, str(GAINS), 0, {}, 100.0, _Log())


def test_pid_g_rate_mismatch_is_reported():
    msgs = []

    class Log(_Log):
        def warn(self, msg):
            msgs.append(msg)

    node_make("PID+g", str(GAINS), 0, {}, 100.0, Log())
    assert any("tuned at 125 Hz" in m for m in msgs), msgs


def test_missing_gains_file_is_refused_not_silently_untuned(tmp_path):
    """A mistyped gains path (e.g. UR7E_BENCH_ROOT unset) must stop the node, not run untuned PID+g."""
    with pytest.raises(ValueError, match="not found"):
        node_make("PID+g", str(tmp_path / "missing.json"), 0, {"kp": 10.0}, 100.0, _Log())
