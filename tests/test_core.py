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


def test_reference_starts_and_ends_at_rest():
    # A reference that ends at full speed and freezes creates a fake error spike
    # at the end of every run (found via the MPC peak-error check).
    ref = figure_eight(speed=1.0)
    assert np.abs(ref.qd[0]).max() < 1e-9 and np.abs(ref.qd[-1]).max() < 1e-9
    assert np.abs(ref.qd[-20:]).max() < 1e-3
    assert np.abs(ref.qd).max() > 1.0  # still a real motion in between


def test_offset_free_mpc_removes_payload_offset():
    from ur7e_bench.controllers.mpc import VelocityMPC
    from ur7e_bench.model import PlantParams

    env = UREnv(plant=PlantParams(extra_payload_kg=2.0), mode="velocity")
    ref = figure_eight(speed=0.25)
    plain = tracking_metrics(env.run(VelocityMPC(offset_free=False), ref))["ee_rmse_mm_steady"]
    of = tracking_metrics(env.run(VelocityMPC(offset_free=True), ref))["ee_rmse_mm_steady"]
    assert of < 0.3 * plain


def _synthetic_robot_poses(Q, base_rot_deg=180.0, flange_offset=(0.0, 0.0, 0.01), noise_m=0.0, seed=0):
    """Fake 'tf2_echo' data: model kinematics seen through a different base frame,
    flange origin and flange axes (all conventions that must not matter)."""
    import importlib.util

    from scipy.spatial.transform import Rotation

    spec = importlib.util.spec_from_file_location("kc", "scripts/kinematics_check.py")
    kc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kc)
    P, R = kc.model_flange_poses(Q)
    B = Rotation.from_euler("z", base_rot_deg, degrees=True).as_matrix()
    C = Rotation.from_euler("xyz", [90, 0, 45], degrees=True).as_matrix()   # different flange axes
    rng = np.random.default_rng(seed)
    P_meas = (P + np.einsum("nij,j->ni", R, np.array(flange_offset))) @ B.T + [0.1, -0.2, 0.05]
    P_meas += rng.normal(0, noise_m, P_meas.shape)
    R_meas = np.einsum("ij,njk,kl->nil", B, R, C)
    return kc, P_meas, R_meas


def test_kinematics_check_passes_through_frame_conventions():
    Q = np.array([[0, -1.57, 1.57, -1.57, -1.57, 0], [0.5, -1.2, 1.0, -1.0, -1.2, 0.3],
                  [-0.7, -2.0, 1.8, -1.2, -1.6, 1.0], [1.2, -1.0, 0.6, -2.0, -1.0, -0.5],
                  [0.2, -1.6, 2.2, -2.2, 1.3, 0.8]])
    kc, P, R = _synthetic_robot_poses(Q, noise_m=1e-4)
    out = kc.compare(Q, P, R)
    assert out["pos_rms_mm"] < 0.5 and out["rel_angle_err_max_deg"] < 0.01


def test_kinematics_check_detects_wrong_link_length():
    Q = np.array([[0, -1.57, 1.57, -1.57, -1.57, 0], [0.5, -1.2, 1.0, -1.0, -1.2, 0.3],
                  [-0.7, -2.0, 1.8, -1.2, -1.6, 1.0], [1.2, -1.0, 0.6, -2.0, -1.0, -0.5],
                  [0.2, -1.6, 2.2, -2.2, 1.3, 0.8]])
    kc, P, R = _synthetic_robot_poses(Q)
    Q_wrong = Q.copy()
    Q_wrong[:, 2] += 0.02  # 'robot' elbow reads 1.1 deg off: must be caught
    out = kc.compare(Q_wrong, P, R)
    assert out["pos_rms_mm"] > 2.0


def _load_servo_id():
    import importlib.util

    spec = importlib.util.spec_from_file_location("sid", "scripts/servo_id.py")
    sid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sid)
    return sid


def test_servo_plan_has_zero_net_motion_and_small_speeds():
    sid = _load_servo_id()
    t, cmd = sid.plan(joint=2)
    assert abs(np.sum(cmd[:, 2]) * sid.DT) < 1e-9
    assert np.abs(cmd).max() <= 0.4 + 1e-12 and np.abs(np.delete(cmd, 2, axis=1)).max() == 0


def _servo_response(sid, cmd, joint):
    import dataclasses

    from ur7e_bench.controllers.base import Controller

    class Player(Controller):
        name, rate_hz, output = "player", 500.0, "velocity"

        def act(self, obs, ref):
            return cmd[min(int(round(obs.t / sid.DT)), len(cmd) - 1)]

    from ur7e_bench.references import REF_DT

    n = len(cmd)
    nr = int(round(n * sid.DT / REF_DT)) + 1   # reference is sampled at 1 kHz, the plan at 500 Hz
    ref = figure_eight(speed=0.25)
    ref = dataclasses.replace(ref, t=np.arange(nr) * REF_DT, q=np.repeat(ref.q[:1], nr, 0),
                              qd=np.zeros((nr, 6)), qdd=np.zeros((nr, 6)), p=np.repeat(ref.p[:1], nr, 0))
    r = UREnv(plant=NOMINAL, mode="velocity").run(Player(), ref)
    assert len(r.qd) >= n - 1                   # the whole plan was played
    m = min(len(r.qd), n)
    return cmd[:m, joint], r.qd[:m, joint]


def test_servo_id_recovers_the_simulators_own_servo():
    # End-to-end: play a step plan through the simulator's velocity servo
    # (placeholders: 50 rad/s, 4 ms, 40 rad/s^2) and check the fit recovers them.
    from ur7e_bench import env as envmod

    sid = _load_servo_id()
    _, cmd = sid.plan(joint=1, amps=(0.25, 1.2))   # 1.2 rad/s step demands 60 > 40 rad/s^2
    fit = sid.fit_joint(*_servo_response(sid, cmd, 1))
    assert abs(fit["wv"] - envmod.SERVO_BANDWIDTH) / envmod.SERVO_BANDWIDTH < 0.15
    assert fit["env_delay_steps"] == envmod.SERVO_DELAY_STEPS   # exact, in env.py's convention
    assert fit["acc_limit"] is not None
    assert abs(fit["acc_limit"] - envmod.SERVO_ACC_LIMIT) / envmod.SERVO_ACC_LIMIT < 0.15
    assert fit["nrmse"] < 0.1


def test_servo_id_flags_unexcited_acceleration_limit():
    # Small steps never reach the limit: it must be reported as not identified.
    sid = _load_servo_id()
    _, cmd = sid.plan(joint=1)                      # default steps <= 0.4 rad/s
    fit = sid.fit_joint(*_servo_response(sid, cmd, 1))
    assert fit["acc_limit"] is None and fit["acc_limit_lower_bound"] > 0


def test_randomization_is_shared_seeded_and_excludes_ood_payload():
    from ur7e_bench import rl_env
    from ur7e_bench.randomization import (
        OOD_PAYLOAD_KG, PAYLOAD_RANGE_KG, TRAIN_SPEEDS, training_conditions,
    )

    a, b = training_conditions(5, seed=3), training_conditions(5, seed=3)
    assert [(p.extra_payload_kg, s) for p, s in a] == [(p.extra_payload_kg, s) for p, s in b]
    assert all(PAYLOAD_RANGE_KG[0] <= p.extra_payload_kg <= PAYLOAD_RANGE_KG[1] for p, _ in a)
    assert all(s in TRAIN_SPEEDS for _, s in a)
    assert OOD_PAYLOAD_KG > PAYLOAD_RANGE_KG[1]          # OOD test stays out of training range
    assert rl_env.TRAIN_SPEEDS is TRAIN_SPEEDS           # RL trains on the same definition


def test_task_space_nmpc_tracks_within_limits_and_on_time():
    from ur7e_bench.controllers.nmpc import TaskSpaceNMPC
    from ur7e_bench.env import VELOCITY_CMD_LIMIT

    c = TaskSpaceNMPC()
    env = UREnv(plant=NOMINAL, mode="velocity")
    cmds = []
    orig = c.act

    def act(obs, ref):
        u = orig(obs, ref)
        cmds.append(u)
        return u

    c.act = act
    r = env.run(c, figure_eight(speed=1.0))
    m = tracking_metrics(r)
    assert m["ee_rmse_mm"] < 2.0 and c.fail_count == 0
    assert np.abs(np.array(cmds)).max() <= VELOCITY_CMD_LIMIT + 1e-6
    assert m["compute_ms_p99"] < 20.0          # must fit in its 20 ms control period


def test_nmpc_linearization_matches_finite_differences():
    # The QP uses the TCP Jacobian; check it against finite differences of FK.
    from ur7e_bench.controllers.nmpc import TaskSpaceNMPC
    from ur7e_bench.model import HOME_Q

    c = TaskSpaceNMPC()
    q = HOME_Q + np.array([0.1, -0.2, 0.3, -0.1, 0.2, 0.4])
    p0, _, Jp, _ = c._fk(q)
    eps = 1e-6
    Jfd = np.column_stack([(c._fk(q + eps * np.eye(6)[i])[0] - p0) / eps for i in range(6)])
    assert np.abs(Jfd - Jp).max() < 1e-5