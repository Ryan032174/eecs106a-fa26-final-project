import mujoco
import numpy as np

from ur7e_bench.controllers.base import Controller, NominalDynamics
from ur7e_bench.controllers.classical import ComputedTorque
from ur7e_bench.env import UREnv
from ur7e_bench.metrics import tracking_metrics
from ur7e_bench.model import HOME_Q, NOMINAL, TORQUE_LIMITS, build_model
from ur7e_bench.references import figure_eight


class Zero(Controller):
    name = "zero"

    def act(self, obs, ref):
        return np.zeros(6)


class Hold(Controller):
    name = "hold"
    output = "position"

    def act(self, obs, ref):
        return ref.q[0]


def test_model_has_torque_motors_with_ur_limits():
    m = build_model(NOMINAL)
    assert m.nu == 6
    np.testing.assert_allclose(m.actuator_ctrlrange[:, 1], TORQUE_LIMITS)
    assert m.actuator_biastype.max() == 0  # no position servo bias


def test_gravity_compensation_holds_pose_with_zero_command():
    # Like UR direct_torque: zero command + robot's gravity comp = arm holds still.
    env = UREnv(plant=NOMINAL, mode="torque")
    ref = figure_eight(speed=0.25)
    r = env.run(Zero(), ref)
    assert np.abs(r.q[-1] - ref.q[0]).max() < 1e-3


def test_position_mode_holds_pose():
    env = UREnv(plant=NOMINAL, mode="position")
    ref = figure_eight(speed=0.25)
    r = env.run(Hold(), ref)
    assert np.abs(r.q[-1] - ref.q[0]).max() < 1e-3


def test_reference_ik_matches_task_path():
    ref = figure_eight(speed=0.5)
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    sid = m.site("tcp").id
    for i in range(0, len(ref.t), 500):
        d.qpos[:] = ref.q[i]
        mujoco.mj_kinematics(m, d)
        assert np.linalg.norm(d.site_xpos[sid] - ref.p[i]) < 1e-6
    assert np.allclose(ref.qd[0], 0) and np.allclose(ref.qdd[0], 0)


def test_inverse_dynamics_is_gravity_free():
    dyn = NominalDynamics()
    tau = dyn.inverse(HOME_Q, np.zeros(6), np.zeros(6))
    assert np.abs(tau).max() < 1e-9  # no gravity term at rest


def test_ctc_tracks_on_nominal_plant():
    env = UREnv(plant=NOMINAL, mode="torque")
    r = env.run(ComputedTorque(), figure_eight(speed=0.5))
    assert tracking_metrics(r)["ee_rmse_mm"] < 2.0


def test_velocity_mode_holds_pose_with_zero_command():
    # UR speedj with zero velocity: the servo holds the arm against gravity.
    env = UREnv(plant=NOMINAL, mode="velocity")
    ref = figure_eight(speed=0.25)
    r = env.run(Zero(), ref)
    assert np.abs(r.q[-1] - ref.q[0]).max() < 1e-3


def test_velocity_pid_tracks_through_servo():
    from ur7e_bench.controllers.classical import VelocityPIDFeedforward

    env = UREnv(plant=NOMINAL, mode="velocity")
    r = env.run(VelocityPIDFeedforward(), figure_eight(speed=0.5))
    assert tracking_metrics(r)["ee_rmse_mm"] < 5.0


def test_rl_env_passes_gymnasium_checker_and_zero_action_is_feedforward():
    import warnings

    from gymnasium.utils.env_checker import check_env

    from ur7e_bench.rl_env import URTrackingEnv

    warnings.filterwarnings("ignore")
    env = URTrackingEnv(speeds=(0.5,), seed=0)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    done = False
    while not done:
        obs, r, term, trunc, _ = env.step(np.zeros(6))
        done = term or trunc
    assert not term  # pure feedforward never trips the safety stop


def test_policy_adapter_runs_in_shared_harness():
    # Any object with predict(obs, deterministic) works (e.g. an SB3 model).
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.rl_env import URTrackingEnv

    class ZeroPolicy:
        def predict(self, obs, deterministic=True):
            assert obs.shape == URTrackingEnv().observation_space.shape
            return np.zeros(6), None

    env = UREnv(plant=NOMINAL, mode="velocity")
    r = env.run(PolicyController(ZeroPolicy(), name="zero-policy"), figure_eight(speed=0.5))
    m = tracking_metrics(r)
    assert np.isfinite(m["ee_rmse_mm"]) and r.rate_hz == 50.0


def test_velocity_mpc_tracks_and_respects_speed_limit():
    from ur7e_bench.controllers.mpc import VelocityMPC
    from ur7e_bench.env import VELOCITY_CMD_LIMIT

    class Recorder:
        def __init__(self, inner):
            self.inner, self.cmds = inner, []
            self.name, self.rate_hz, self.output = inner.name, inner.rate_hz, inner.output

        def reset(self, ref):
            self.inner.reset(ref)

        def act(self, obs, ref):
            u = self.inner.act(obs, ref)
            self.cmds.append(u)
            return u

    mpc = VelocityMPC()
    rec = Recorder(mpc)
    env = UREnv(plant=NOMINAL, mode="velocity")
    r = env.run(rec, figure_eight(speed=1.0))
    assert tracking_metrics(r)["ee_rmse_mm"] < 2.0
    assert mpc.fail_count == 0
    assert np.abs(np.array(rec.cmds)).max() <= VELOCITY_CMD_LIMIT + 1e-6