"""Robustness-sweep plant knobs: defaults leave the benchmark unchanged; each knob does what it says."""
import dataclasses

import numpy as np

from ur7e_bench.constraints import SERVO_BANDWIDTH
from ur7e_bench.env import SERVO_DELAY_STEPS, UREnv
from ur7e_bench.model import PlantParams


def test_default_plant_keeps_the_nominal_servo():
    env = UREnv(plant=PlantParams(), mode="velocity")
    assert env._servo_bw == SERVO_BANDWIDTH and env._servo_delay == SERVO_DELAY_STEPS


def test_servo_knobs_change_the_response():
    def first_motion(plant):
        env = UREnv(plant=plant, mode="velocity")
        q0 = np.array([-1.571, -1.571, 1.571, -1.571, -1.571, 0.0])
        env.reset(q0)
        qd = []
        for _ in range(20):
            env._stream_step(np.full(6, 0.2))
            qd.append(env._obs().qd[5])
        return np.array(qd)
    nominal = first_motion(PlantParams())
    slow = first_motion(dataclasses.replace(PlantParams(), servo_bandwidth_scale=0.5))
    late = first_motion(dataclasses.replace(PlantParams(), servo_delay_steps=6))
    assert slow[10] < nominal[10]                                   # longer time constant: slower rise
    assert np.argmax(late > 1e-4) > np.argmax(nominal > 1e-4)       # longer delay: later start


def test_refined_row_builds_the_refined_controller():
    """The extra (refined) row is built by the factory from its own gains, under its own name."""
    import importlib.util
    import json
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("robustness_sweep", root / "scripts/robustness_sweep.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    path, src, shown = rs.EXTRA_CLASSICAL[0]
    assert rs.factory_name(shown) == src and rs.factory_name(src) == src
    if not (root / path).exists():
        return
    params = json.loads((root / path).read_text())["controllers"][src][0]["best_params"]
    for factor, level in (("noise", 1), ("rate", 0.5)):
        ctrl = rs._controller(("classical", shown, 0, dict(params)), factor, level)
        assert ctrl.name.startswith("PID+ModelFF")
