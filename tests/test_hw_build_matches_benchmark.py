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
