import pathlib

import mujoco
import numpy as np
import pytest

from ur7e_bench.controllers.base import Controller, NominalDynamics
from ur7e_bench.controllers.classical import ComputedTorque
from ur7e_bench.env import UREnv
from ur7e_bench.metrics import tracking_metrics
from ur7e_bench.model import HOME_Q, NOMINAL, TORQUE_LIMITS, build_model
from ur7e_bench.references import TASKS, figure_eight, wrist_sweep

ROOT = pathlib.Path(__file__).resolve().parent.parent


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


def test_hande_mount_preserves_arm_interface_and_scales_all_tool_inertias():
    from ur7e_bench.model import GRIPPER_MASS_KG, PlantParams, TCP_OFFSET_M

    nominal = build_model(NOMINAL)
    loaded = build_model(PlantParams(gripper_mass_kg=1.4, extra_payload_kg=2.0))
    assert nominal.nq == nominal.nv == nominal.nu == 6
    bodies = [nominal.body(name).id for name in
              ("hande_hande", "hande_hande_left_finger", "hande_hande_right_finger")]
    assert abs(nominal.body_mass[bodies].sum() - GRIPPER_MASS_KG) < 1e-10    # 1.07 kg (Robotiq)
    r = 1.4 / GRIPPER_MASS_KG
    np.testing.assert_allclose(loaded.body_mass[bodies], nominal.body_mass[bodies] * r)
    np.testing.assert_allclose(loaded.body_inertia[bodies], nominal.body_inertia[bodies] * r)
    np.testing.assert_allclose(nominal.site("tcp").pos, [0, 0, TCP_OFFSET_M])
    np.testing.assert_allclose(loaded.body("payload").pos, [0, 0, TCP_OFFSET_M])
    assert loaded.body("payload").mass[0] == 2.0
    data = mujoco.MjData(nominal)
    data.qpos[:] = HOME_Q
    mujoco.mj_forward(nominal, data)
    flange = nominal.site("attachment_site").id
    housing = nominal.body("hande_hande").id
    np.testing.assert_allclose(data.xpos[housing], data.site_xpos[flange], atol=1e-12)
    np.testing.assert_allclose(data.xmat[housing], data.site_xmat[flange], atol=1e-12)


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
        obs, r, term, trunc, info = env.step(np.zeros(6))
        done = term or trunc
    assert term and not trunc and not info["failed"]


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
    # System-identification steps intentionally leave this synthetic static
    # reference. Only benchmark tracking episodes use its tracking-error guard.
    r = UREnv(plant=NOMINAL, mode="velocity").run(Player(), ref, tracking_guard=False)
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


def test_wrist_task_is_hard_but_kinematically_consistent():
    """The hard task holds pose exactly in IK, starts and ends at rest, stays near the
    wrist singularity, and its joint reference exceeds the speed limit only at high speed."""
    slow, fast = wrist_sweep(speed=0.25), wrist_sweep(speed=1.0)
    assert set(TASKS) == {"circle", "figure8", "figure8_tuck", "wrist"}
    assert slow.limit_ratio < 1.0 < fast.limit_ratio
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    sid = m.site("tcp").id
    for k in range(0, len(fast.t), 250):
        d.qpos[:] = fast.q[k]
        mujoco.mj_kinematics(m, d)
        assert np.linalg.norm(d.site_xpos[sid] - fast.p[k]) < 1e-6
        E = d.site_xmat[sid].reshape(3, 3) @ fast.R.T
        assert np.degrees(np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1))) < 1e-3
    assert np.abs(fast.q[:, 4]).max() < 0.5          # wrist_2 stays close to its singular value 0
    for ref in (slow, fast):
        assert np.allclose(ref.qd[[0, -1]], 0)


def test_build_model_is_safe_in_parallel():
    """Each build compiles its own file: concurrent builds with different plants
    must each get their own masses (a shared file once let runs read each other's)."""
    from concurrent.futures import ThreadPoolExecutor
    from ur7e_bench.model import PlantParams
    payloads = [0.0, 0.5, 1.0, 1.5] * 3

    def total_mass(kg):
        return float(build_model(PlantParams(extra_payload_kg=kg)).body_mass.sum())

    with ThreadPoolExecutor(max_workers=6) as ex:
        masses = list(ex.map(total_mass, payloads))
    base = masses[0]
    assert np.allclose(np.array(masses) - base, np.array(payloads) - payloads[0], atol=1e-9)
    import os
    import pathlib
    mine = f"_generated_{os.getpid()}_*.xml"   # other processes (a running tuner) may have files in flight
    assert list((pathlib.Path(__file__).resolve().parent.parent / "models" / "ur5e").glob(mine)) == []


def test_pose_cost_counts_orientation():
    """The pose cost adds (0.1 m * angle)^2; the position cost ignores orientation."""
    from ur7e_bench.metrics import episode_cost
    ref = wrist_sweep(speed=0.25)

    class R:  # minimal rollout: perfect position, constant 1 deg orientation error
        pass
    n = 50
    a = np.radians(1.0)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R.t = np.arange(n) * 0.002
    R.tcp = R.tcp_ref = np.zeros((n, 3))
    R.tau = np.zeros((n, 6))
    R.tcp_R = np.repeat((Rz @ ref.R)[None], n, axis=0)
    R.tcp_R_ref = ref.R
    assert episode_cost(R) == 0.0
    assert np.isclose(episode_cost(R, ori_lever_m=0.1), (0.1 * a) ** 2)


def test_rl_unsafe_ending_never_pays():
    """An unsafe ending must cost more than finishing the episode at the worst
    per-step reward, or PPO learns to end episodes early (seen in the first run)."""
    from ur7e_bench import rl_env
    from ur7e_bench.metrics import MAX_STREAM_COST
    env = rl_env.URTrackingEnv(seed=0, reward_mode="exact")
    env.reset(seed=0)
    done, steps, total_reward = False, 0, 0.0
    while not done:
        _, r, term, trunc, info = env.step(np.ones(6))  # full-scale action: drifts until unsafe
        total_reward += r
        steps += 1
        done = term or trunc
    assert term, "expected the constant full action to become unsafe"
    assert info["failed"] and env.stream_steps < env.total_stream_steps
    assert info["episode_cost"] == np.inf
    assert total_reward < -env.reward_scale * MAX_STREAM_COST
    assert np.isclose(total_reward, -info["ppo_episode_cost"])


def test_policy_controller_applies_training_normalization():
    """A policy trained with VecNormalize must see normalized observations at evaluation."""
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.rl_env import build_obs

    seen = []

    class Spy:
        def predict(self, o, deterministic=True):
            seen.append(o.copy())
            return np.zeros(6), None

    ref = figure_eight(speed=0.5)
    raw = build_obs(ref.q[0], np.zeros(6), 0.0, ref, np.zeros(6))
    mean, var = raw + 1.0, np.full(raw.shape, 4.0)
    c = PolicyController(Spy(), obs_mean=mean, obs_var=var)
    c.reset(ref)

    class Obs:
        t, q, qd = 0.0, ref.q[0], np.zeros(6)
    c.act(Obs, ref)
    assert np.allclose(seen[-1], -0.5, atol=1e-6)          # (raw - (raw + 1)) / sqrt(4)


def test_model_matches_class_ur7e_kinematics():
    """Our arm matches the course's UR7e kinematics (Lab 3 ur7e_flattened.urdf, base_link
    frame, product of exponentials) to < 2 mm L2 and < 0.01 deg over random configurations,
    after one constant tool-frame offset (Menagerie's wrist_3_link origin sits 99 mm behind
    the class's flange frame; our TCP site is TCP_OFFSET_M in front of it: the Hand-E fingertips)"""
    from scipy.linalg import expm
    q_pts = np.array([[0, 0, .1625], [0, 0, .1625], [.425, 0, .1625], [.817, .1333, .1625],
                      [.817, .1333, .06285], [.817, .233, .06285]])
    w = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, -1], [0, 1, 0.]])
    g0 = np.eye(4)
    g0[:3, :3] = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]
    g0[:3, 3] = [.817, .233, .06285]

    def hat(v):
        return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    def class_fk(q):
        g = np.eye(4)
        for i in range(6):
            X = np.zeros((4, 4))
            X[:3, :3] = hat(w[i])
            X[:3, 3] = -np.cross(w[i], q_pts[i])
            g = g @ expm(X * q[i])
        return g @ g0

    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    base, tcp = m.body("base").id, m.site("tcp").id

    def ours(q):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        Gb, G = np.eye(4), np.eye(4)
        Gb[:3, :3], Gb[:3, 3] = d.xmat[base].reshape(3, 3), d.xpos[base]
        G[:3, :3], G[:3, 3] = d.site_xmat[tcp].reshape(3, 3), d.site_xpos[tcp]
        return np.linalg.inv(Gb) @ G

    off = np.linalg.inv(class_fk(np.zeros(6))) @ ours(np.zeros(6))
    from ur7e_bench.model import TCP_OFFSET_M
    assert abs(off[2, 3] - TCP_OFFSET_M) < 0.005             # TCP beyond the flange
    rng = np.random.default_rng(0)
    for _ in range(100):
        q = rng.uniform(-np.pi, np.pi, 6)
        A, B = class_fk(q) @ off, ours(q)
        assert np.linalg.norm(A[:3, 3] - B[:3, 3]) < 2e-3
        E = A[:3, :3].T @ B[:3, :3]
        assert np.degrees(np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1))) < 1e-2


def test_hardware_reorder_and_plan_validation():
    """Joint states are reordered by name; unsafe step plans are rejected before anything moves."""
    from ur7e_bench.hardware import JOINT_ORDER, PlanError, StepLimits, reorder, validate_plan
    import importlib.util
    names = ["shoulder_pan_joint", "wrist_2_joint", "wrist_3_joint", "wrist_1_joint",
             "elbow_joint", "shoulder_lift_joint"]                 # order seen on the lab arm
    vals = [1, 5, 6, 4, 3, 2]
    assert list(reorder(names, vals)) == [1, 2, 3, 4, 5, 6]
    with pytest.raises(KeyError):
        reorder(names[:5], vals[:5])
    spec = importlib.util.spec_from_file_location("servo_id", ROOT / "scripts" / "servo_id.py")
    sid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sid)
    t, cmd = sid.plan(4, amps=(0.1, 0.25, 0.4))
    assert validate_plan(t, cmd, StepLimits()) == 4
    bad = cmd.copy(); bad[:, 0] = cmd[:, 4]                         # two joints
    with pytest.raises(PlanError):
        validate_plan(t, bad, StepLimits())
    with pytest.raises(PlanError):                                  # 0.4 rad/s > allowed 0.2
        validate_plan(t, cmd, StepLimits(max_speed=0.2))
    drift = cmd.copy(); drift[cmd[:, 4] < 0, 4] = 0.0               # never comes back
    with pytest.raises(PlanError):
        validate_plan(t, drift, StepLimits())
    with pytest.raises(PlanError):                                  # above the course's 1 rad/s cap
        StepLimits(max_speed=1.5)
    assert len(JOINT_ORDER) == 6


def test_step_test_runner_logs_a_fittable_run_and_aborts_safely(tmp_path):
    """Feed the runner a simulated servo: it finishes, its log fits back to the servo
    parameters through servo_id.py's CSV reader, and it aborts on excursion or gaps."""
    from ur7e_bench.hardware import LOG_HEADER, StepTestRunner, write_csv
    import importlib.util
    import subprocess
    import sys
    spec = importlib.util.spec_from_file_location("servo_id", ROOT / "scripts" / "servo_id.py")
    sid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sid)
    t, cmd = sid.plan(5, amps=(0.1, 0.25, 0.4))
    runner = StepTestRunner(t, cmd)
    wv, d, amax = 40.0, 2, 30.0
    q, v, hist = np.zeros(6), np.zeros(6), []
    k = 0
    while runner.status in ("running", "settling"):
        tk = k * sid.DT
        u = runner.step(tk, q, v)
        hist.append(u[5])
        ud = hist[-1 - d] if len(hist) > d else 0.0
        v = v.copy()
        v[5] += sid.DT * np.clip(wv * (ud - v[5]), -amax, amax)
        q = q + sid.DT * v
        k += 1
    assert runner.status == "done"
    log = tmp_path / "step.csv"
    write_csv(log, LOG_HEADER, runner.rows)
    out = tmp_path / "fit.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "servo_id.py"), "fit", str(log), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    import json
    fit = json.loads(out.read_text())["joint5"]
    assert abs(fit["wv"] - wv) / wv < 0.15 and fit["nrmse"] < 0.1

    runner = StepTestRunner(t, cmd)                                  # excursion -> abort, zero command
    runner.step(0.0, np.zeros(6), np.zeros(6))
    q_far = np.zeros(6); q_far[5] = 0.6
    assert not np.any(runner.step(1.0, q_far, np.zeros(6)))
    assert runner.status.startswith("aborted")
    runner = StepTestRunner(t, cmd)                                  # 60 ms gap (seen on the lab arm) is
    runner.step(0.0, np.zeros(6), np.zeros(6))                       # under the 0.1 s limit; 0.2 s is not
    runner.step(0.06, np.zeros(6), np.zeros(6))
    assert runner.status == "running"
    runner.step(0.26, np.zeros(6), np.zeros(6))
    assert runner.status.startswith("aborted")


def test_viewer_draws_paths_without_a_window():
    """view.py's path drawing fills a MuJoCo scene (checked without opening a window)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("view", ROOT / "scripts" / "view.py")
    view = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    from ur7e_bench.controllers.classical import VelocityPIDFeedforward
    env, r = view.simulate(VelocityPIDFeedforward(), "figure8", 1.0, 0.0)
    segs = view.path_segments(r.tcp_ref, max_segments=200)
    assert 100 < len(segs) <= 200
    scn = mujoco.MjvScene(env.model, maxgeom=300)
    view.add_path(scn, segs, view.REF_RGBA)
    view.add_path(scn, segs, view.ACT_RGBA)                  # overflow is clipped, not an error
    assert scn.ngeom == 300


def test_feasible_reference_respects_limits_and_stays_on_path():
    """The re-planned joint reference obeys the speed limit where the IK reference
    cannot, and keeps the tool close to the original path."""
    from ur7e_bench.model import VELOCITY_LIMITS
    from ur7e_bench.references import feasible_joint_reference
    ref = wrist_sweep(speed=1.0)
    assert ref.limit_ratio > 1.0
    plan = feasible_joint_reference(ref, w_ori=1e-2)
    assert np.all(np.abs(plan.qd) <= VELOCITY_LIMITS * 0.95 + 1e-9)
    assert np.all(np.abs(np.diff(plan.qd, axis=0)) <= 40.0 * 1e-3 + 1e-9)
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    sid = m.site("tcp").id
    err = []
    for k in range(0, len(plan.t), 10):
        d.qpos[:] = plan.q[k]
        mujoco.mj_kinematics(m, d)
        err.append(np.linalg.norm(d.site_xpos[sid] - ref.p[k]))
    assert np.sqrt(np.mean(np.square(err))) < 2e-3          # L2 position error, RMS over time
    assert plan.p is ref.p and plan.name.endswith("_feasible")


def test_factory_builds_per_joint_and_feasible_controllers():
    from ur7e_bench.controllers.factory import FeasibleReference, NAMES, make_controller
    p = {f"kp{j + 1}": float(j + 1) for j in range(6)} | {f"ki{j + 1}": 0.0 for j in range(6)}
    pid = make_controller("VelPID+FF", p)
    assert np.allclose(pid.kp, [1, 2, 3, 4, 5, 6])
    mpc = make_controller("MPC", {"rate_hz": 100, "w_v": 1e-4, "w_du": 1e-4, "dist_gain": 0.5})
    assert mpc.N == 20 and mpc.rate_hz == 100.0                 # 0.2 s preview window
    f = make_controller("MPC (feasible ref)", {"rate_hz": 50, "w_v": 1e-4, "w_du": 1e-4,
                                               "dist_gain": 0.5, "plan_w_ori": 1e-2})
    assert isinstance(f, FeasibleReference) and f.rate_hz == 50.0
    ref = wrist_sweep(speed=0.5)
    f.reset(ref)
    assert f.plan.name.endswith("_feasible")
    with pytest.raises(KeyError):
        make_controller("LQR", {})
    assert "NMPC" in NAMES


def test_converged_callback_stops_on_plateau():
    import importlib.util
    import optuna
    spec = importlib.util.spec_from_file_location("tune", ROOT / "scripts" / "tune.py")
    tune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(lambda tr: 1.0, n_trials=500, callbacks=[tune.Converged(10, 5, 0.01)])
    assert len(study.trials) == 10                                # flat objective: stops at min_trials


def test_torque_mpc_and_nmpc_track_and_respect_the_speed_limit():
    """Torque MPC/NMPC: small error on the figure-8, and on the infeasible wrist task they
    hold the joint speed limit (no protective stop), unlike CTC on the raw IK reference."""
    from ur7e_bench.controllers.factory import make_controller
    fig8 = figure_eight(speed=1.0)
    for name in ("MPC", "NMPC"):
        c = make_controller(name, {"rate_hz": 100, "w_v": 1e-3, "w_a": 1e-6, "dist_gain": 0.3}, mode="torque")
        r = UREnv(mode="torque", seed=0).run(c, fig8)
        assert not r.failed and c.fail_count == 0
        assert tracking_metrics(r)["ee_rmse_mm"] < 2.0
    wrist = wrist_sweep(speed=1.0)
    mpc = make_controller("MPC", {"rate_hz": 100, "w_v": 1e-3, "w_a": 1e-6, "dist_gain": 0.3}, mode="torque")
    assert not UREnv(mode="torque", seed=0).run(mpc, wrist).failed
    ctc = make_controller("CTC", {"wn": 40.0, "zeta": 1.0}, mode="torque")
    r = UREnv(mode="torque", seed=0).run(ctc, wrist)
    assert r.failed and r.failure_reason in ("joint_speed_limit", "joint_tracking_error", "stream_cost_limit")


def test_protective_stop_fails_the_episode_and_costs_more_than_finishing():
    """Torque mode: a joint over its speed limit is a protective stop (a failure under the shared
    rule); its finite tuning objective is worse than any completed episode's."""
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.metrics import MAX_STREAM_COST, episode_cost, ppo_episode_cost, training_episode_cost
    env = UREnv(mode="torque", seed=0)
    env.data.qvel[:] = 0.0
    env.data.qvel[5] = 4.0                                   # above PROTECTIVE_STOP_SPEED (pi)
    ref = wrist_sweep(speed=1.0)
    assert env.check_failure(ref, 0.0) == "joint_speed_limit"
    ctc = make_controller("CTC", {"wn": 40.0, "zeta": 1.0}, mode="torque")
    r = UREnv(mode="torque", seed=0).run(ctc, ref)
    assert r.failed and len(r.t) < r.expected_stream_steps
    assert episode_cost(r) == np.inf
    assert training_episode_cost(r) >= MAX_STREAM_COST          # every completed episode is below this
    assert np.isfinite(ppo_episode_cost(r, 1000.0))

def test_factory_torque_names():
    from ur7e_bench.controllers.factory import FeasibleReference, TORQUE_NAMES, make_controller
    from ur7e_bench.controllers.torque_mpc import TorqueMPC
    for name in TORQUE_NAMES:
        params = {"MPC": {"rate_hz": 50}, "NMPC": {"rate_hz": 50}}.get(name.split(" ")[0], {})
        c = make_controller(name, params, mode="torque")
        assert c.output == "torque"
        assert isinstance(c, FeasibleReference) == name.endswith("(feasible ref)")
    assert make_controller("MPC", {"rate_hz": 100}, mode="torque").N == 20
    assert isinstance(make_controller("MPC", {"rate_hz": 50}, mode="torque"), TorqueMPC)
    with pytest.raises(KeyError):
        make_controller("VelPID+FF", {}, mode="torque")


def test_tuner_resumes_from_its_checkpoint(tmp_path):
    """tune.py saves after each controller and skips controllers already in the checkpoint."""
    import json
    import subprocess
    import sys
    out = tmp_path / "gains.json"
    cmd = [sys.executable, str(ROOT / "scripts" / "tune.py"), "--mode", "torque", "--dr", "1", "--seeds", "1",
           "--trials", "1", "--only", "CTC", "PID+FF", "--out", str(out)]
    # a checkpoint from an interrupted run that had finished CTC (same settings)
    first = subprocess.run(cmd[:-5] + ["--only", "CTC", "--out", str(tmp_path / "x.json")],
                           capture_output=True, text=True, timeout=600)
    assert first.returncode == 0, first.stdout + first.stderr
    done = json.loads((tmp_path / "x.json").read_text())
    done["controllers"]["CTC"][0]["best_cost"] = -1.0              # marker: must be kept, not re-tuned
    (tmp_path / "gains.partial.json").write_text(json.dumps(done))
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "resuming" in res.stdout
    final = json.loads(out.read_text())
    assert final["controllers"]["CTC"][0]["best_cost"] == -1.0
    assert "PID+FF" in final["controllers"] and not (tmp_path / "gains.partial.json").exists()


def test_viewer_loads_tuned_gains(tmp_path, monkeypatch):
    """view.make_controller builds the controller from a gains file (both interfaces)."""
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("view", ROOT / "scripts" / "view.py")
    view = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    path = tmp_path / "g.json"
    monkeypatch.setattr(view, "gains_file", lambda task, cost, mode="velocity": path)
    path.write_text(json.dumps({"controllers": {"CTC": [{"seed": 0, "best_params": {"wn": 30.0, "zeta": 1.0}}]}}))
    assert view.make_controller("CTC", "figure8", "position", 0, 0, mode="torque").name == "CTC"
    path.write_text(json.dumps({"controllers": {"MPC": [{"seed": 0, "best_params": {"rate_hz": 50}}]}}))
    assert view.make_controller("MPC", "figure8", "position", 0, 0).output == "velocity"


# ---- PID + gravity baseline (ur7e_bench/controllers/pid_gravity.py) ----------

class _FixedRef:
    """Minimal stand-in for references.Reference: one constant sample."""

    def __init__(self, q, qd, qdd=None):
        self.q = np.atleast_2d(q)
        self._s = (np.asarray(q, float), np.asarray(qd, float), np.zeros(6) if qdd is None else qdd)

    def at(self, t):
        return self._s


def test_pid_gravity_equals_velpid_ff_when_unclamped():
    from types import SimpleNamespace

    from ur7e_bench.controllers.classical import VelocityPIDFeedforward
    from ur7e_bench.controllers.pid_gravity import VelocityPIDGravity

    rng = np.random.default_rng(0)
    ref = _FixedRef(HOME_Q + 0.01, np.full(6, 0.05))
    a = VelocityPIDFeedforward(kp=20.0, ki=300.0, rate_hz=125.0)
    b = VelocityPIDGravity(kp=20.0, ki=300.0, kd=0.0, i_limit=np.inf, alpha=1.0, rate_hz=125.0)
    a.reset(ref), b.reset(ref)
    for k in range(50):
        obs = SimpleNamespace(t=k / 125.0, q=HOME_Q + rng.normal(0, 1e-3, 6), qd=rng.normal(0, 1e-2, 6))
        np.testing.assert_allclose(a.act(obs, ref), b.act(obs, ref), atol=1e-12)


def test_pid_gravity_integral_is_clamped():
    from types import SimpleNamespace

    from ur7e_bench.controllers.pid_gravity import VelocityPIDGravity

    ref = _FixedRef(HOME_Q + 0.05, np.zeros(6))
    c = VelocityPIDGravity(kp=0.0, ki=500.0, i_limit=0.2)
    c.reset(ref)
    obs = SimpleNamespace(t=0.0, q=HOME_Q, qd=np.zeros(6))
    for _ in range(2000):
        c.act(obs, ref)
    assert np.all(np.abs(c.last_terms["u_i"]) <= 0.2 + 1e-12)


def test_pid_gravity_torque_output_is_gravity_free():
    # On the reference and at rest the controller sends 0: gravity comes from
    # the robot (UREnv adds the nominal g(q), as UR direct_torque does).
    from types import SimpleNamespace

    from ur7e_bench.controllers.pid_gravity import TorquePIDGravity

    ref = _FixedRef(HOME_Q, np.zeros(6))
    c = TorquePIDGravity()
    c.reset(ref)
    u = c.act(SimpleNamespace(t=0.0, q=HOME_Q, qd=np.zeros(6)), ref)
    np.testing.assert_allclose(u, 0.0, atol=1e-9)


def test_pid_gravity_tracks_through_servo():
    from ur7e_bench.controllers.pid_gravity import VelocityPIDGravity

    env = UREnv(plant=NOMINAL, mode="velocity")
    r = env.run(VelocityPIDGravity(), figure_eight(speed=0.5))
    assert tracking_metrics(r)["ee_rmse_mm"] < 5.0


def test_pid_gravity_clamp_keeps_ood_payload_stable():
    # Gains of VelPID+FF tuning seed 2 (results/tuned_gains_velocity_dr.json),
    # which goes unstable with the unmodeled +2 kg payload; the integral clamp
    # keeps the same kp/ki stable.
    from ur7e_bench.controllers.pid_gravity import VelocityPIDGravity
    from ur7e_bench.model import PlantParams

    env = UREnv(plant=PlantParams(extra_payload_kg=2.0), mode="velocity", sensor_noise_std=1e-4)
    c = VelocityPIDGravity(kp=25.24, ki=620.7, i_limit=0.3, rate_hz=500.0)
    r = env.run(c, figure_eight(speed=0.5))
    assert tracking_metrics(r)["ee_rmse_mm"] < 5.0


def test_shaped_reward_ranks_tracking_and_never_pays_to_fail():
    """PPO's default "shaped" reward: better tracking earns more, a failure always costs
    more than finishing at the per-decision floor, and info[] still carries the exact
    shared objective used for checkpoint selection."""
    from ur7e_bench import rl_env
    from ur7e_bench.metrics import ppo_episode_cost  # noqa: F401  (objective used in info)

    def run(action):
        env = rl_env.URTrackingEnv(plant=NOMINAL, randomize=False, sensor_noise_std=0, speeds=(0.5,))
        env.reset(seed=0)
        total, last, n, done = 0.0, 0.0, 0, False
        while not done:
            _, r, term, trunc, info = env.step(action)
            total, last, n = total + r, r, n + 1
            done = term or trunc
        return total, last, n, info, env

    good, _, _, info_good, _ = run(np.zeros(6))
    assert not info_good["failed"] and np.isfinite(info_good["ppo_episode_cost"])
    worse, _, _, info_worse, _ = run(np.full(6, 0.02))    # small constant velocity bias
    assert not info_worse["failed"] and worse < good
    _, last, n_bad, info_bad, env = run(np.ones(6))       # drifts until it fails
    assert info_bad["failed"]
    decisions = int(np.ceil(env.total_stream_steps / env.every))
    # ending early never pays: the failing decision is charged at least the floor for
    # itself and for every decision it skipped (finishing at the floor is never worse)
    assert last <= -rl_env.SHAPED_STEP_FLOOR * (decisions - n_bad + 1)


def test_model_feedforward_beats_plain_feedforward_with_the_same_gains():
    """PID+ModelFF (Mihir): delay preview + servo-lag inversion in the feedforward cut the
    lag error of plain qd_ref feedforward at identical feedback gains (nominal plant)."""
    from ur7e_bench.controllers.classical import VelocityPIDFeedforward
    from ur7e_bench.controllers.model_ff import VelocityModelFF
    ref = figure_eight(speed=1.0)
    plain = UREnv(plant=NOMINAL, mode="velocity", seed=0).run(VelocityPIDFeedforward(kp=5.0, ki=0.0), ref)
    model = UREnv(plant=NOMINAL, mode="velocity", seed=0).run(
        VelocityModelFF(kp=5.0, ki=0.0, kd=0.0), ref)
    assert not plain.failed and not model.failed
    assert tracking_metrics(model)["ee_rmse_mm"] < 0.7 * tracking_metrics(plain)["ee_rmse_mm"]
    # clamps: even with huge gains, no speed or servo-acceleration violation is ever
    # counted by the shared constraint monitor (same inequalities as MPC)
    aggressive = UREnv(plant=NOMINAL, mode="velocity", seed=0).run(
        VelocityModelFF(kp=300.0, ki=50.0, kd=2.0), wrist_sweep(speed=1.0))
    assert not aggressive.constraint_speed.any() and not aggressive.constraint_acceleration.any()


def test_ctc_integral_term_removes_payload_offset():
    """CTC with ki_frac > 0 (PID computed torque) beats PD computed torque under an
    unmodeled payload; ki_frac = 0 keeps the classic PD law."""
    from ur7e_bench.model import PlantParams
    ref = figure_eight(speed=0.5)
    plant = PlantParams(extra_payload_kg=2.0)
    pd = UREnv(plant=plant, mode="torque", seed=0).run(ComputedTorque(wn=20.0, zeta=1.0), ref)
    pid = UREnv(plant=plant, mode="torque", seed=0).run(ComputedTorque(wn=20.0, zeta=1.0, ki_frac=0.5,
                                                                     i_limit=0.05), ref)
    assert tracking_metrics(pid)["ee_rmse_mm"] < tracking_metrics(pd)["ee_rmse_mm"]


def test_velocity_pids_get_the_shared_servo_limiter():
    """VelPID+FF and PID+g run behind the same speed/servo-acceleration box MPC enforces:
    even aggressive gains never trigger the shared constraint monitor."""
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.controllers.limiter import Limited
    ref = wrist_sweep(speed=1.0)
    for name, p in (("VelPID+FF (feasible ref)", dict(kp=300.0, ki=50.0)),
                    ("PID+g (feasible ref)", dict(kp=300.0, ki=50.0, kd=2.0))):
        ctrl = make_controller(name, p)
        assert isinstance(ctrl, Limited) and ctrl.name == name
        r = UREnv(plant=NOMINAL, mode="velocity", seed=0).run(ctrl, ref)
        assert not r.constraint_speed.any() and not r.constraint_acceleration.any()
    assert not isinstance(make_controller("PID+g", {}, mode="torque"), Limited)


def test_policy_interface_v2_matches_between_training_env_and_evaluation_controller():
    """v2 (integral features, 100 Hz decisions): the training env and the PolicyController
    used for evaluation see identical observations on the same plant/noise stream, and v1
    keeps the original 90 features at 50 Hz."""
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.rl_env import URTrackingEnv
    ref = figure_eight(speed=0.5)
    for version, dim, every in (("v1", 90, 10), ("v2", 96, 5)):
        env = URTrackingEnv(plant=NOMINAL, randomize=False, interface=version)
        assert env.observation_space.shape == (dim,) and env.every == every
        obs, _ = env.reset(seed=0, options={"reference": ref, "sim_seed": 7, "speed": 0.5})
        train_obs = [obs]
        for k in range(30):
            obs, *_ = env.step(np.full(6, 0.1 * np.sin(k), dtype=np.float32))
            train_obs.append(obs)
        seen = []

        class Recorder:
            def predict(self, features, deterministic=True):
                seen.append(features.copy())
                return np.full(6, 0.1 * np.sin(len(seen) - 1), dtype=np.float32), None

        ctrl = PolicyController(Recorder(), interface=version)
        from ur7e_bench.env import MEASURED_JOINT_NOISE_STD
        UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=7).run(ctrl, ref)
        assert ctrl.rate_hz == 500.0 / every
        np.testing.assert_allclose(np.array(seen[:31]), np.array(train_obs), atol=1e-6)
        if version == "v2":
            assert np.any(np.abs(np.array(seen)[:, 90:]) > 0)   # integral features are live


def test_residual_rl_env_matches_evaluation_controller():
    """Residual RL: the training env and ResidualPolicyController (evaluation) run identical
    commands on the same plant/noise stream, a zero residual reproduces the base controller
    exactly, and the guard follows the base's feasible plan."""
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.controllers.learned import ResidualPolicyController
    from ur7e_bench.env import MEASURED_JOINT_NOISE_STD
    from ur7e_bench.rl_env import URTrackingEnv
    base_name, params = "PID+ModelFF (feasible ref)", dict(kp=30.0, ki=500.0, kd=1.0, i_limit=0.05)
    ref = wrist_sweep(speed=0.5)
    actions = [np.full(6, 0.2 * np.sin(0.3 * k), dtype=np.float32) for k in range(400)]

    env = URTrackingEnv(plant=NOMINAL, randomize=False, task="wrist", cost="pose",
                        residual_base=base_name, residual_params=params)
    obs, _ = env.reset(seed=0, options={"reference": ref, "sim_seed": 7, "speed": 0.5})
    train_obs, train_q = [obs], []
    for a in actions:
        obs, _, done, _, info = env.step(a)
        train_obs.append(obs)
        train_q.append(env.sim.data.qpos.copy())   # true state (obs.q is noisy)
        if done:
            break
    assert not info["failed"]

    seen = []

    class Replay:
        def predict(self, features, deterministic=True):
            seen.append(features.copy())
            return actions[len(seen) - 1], None

    ctrl = ResidualPolicyController(make_controller(base_name, params), Replay())
    r = UREnv(plant=NOMINAL, mode="velocity", sensor_noise_std=MEASURED_JOINT_NOISE_STD, seed=7).run(
        ctrl, ref, ori_lever_m=0.1)
    n = len(train_q)
    np.testing.assert_allclose(np.array(seen[:n]), np.array(train_obs[:n]), atol=1e-6)
    np.testing.assert_allclose(r.q[9::10][:n], np.array(train_q), atol=1e-9)
    assert not r.constraint_speed.any() and not r.constraint_acceleration.any()

    # zero residual == the base controller alone
    class Zero:
        def predict(self, features, deterministic=True):
            return np.zeros(6, dtype=np.float32), None

    r0 = UREnv(plant=NOMINAL, mode="velocity", seed=3).run(
        ResidualPolicyController(make_controller(base_name, params), Zero()), ref)
    rb = UREnv(plant=NOMINAL, mode="velocity", seed=3).run(make_controller(base_name, params), ref)
    np.testing.assert_allclose(r0.q, rb.q, atol=1e-9)


def test_numpy_policy_matches_mlp_and_hardware_rehearsal_runs(tmp_path):
    """The NumPy actor reproduces an MLP forward pass (tanh, clipped mean), an exported .npz
    loads as the benchmark's PolicyController, and the hardware rehearsal (node code path:
    build.make_controller + HardwareSession) completes PID+g on the slow figure-8."""
    import json
    import sys
    from ur7e_bench.controllers.numpy_policy import NumpyMLPPolicy, load_policy_npz
    rng = np.random.default_rng(0)
    w = [rng.normal(size=(8, 90)) * 0.1, rng.normal(size=(8, 8)) * 0.1, rng.normal(size=(6, 8))]
    b = [rng.normal(size=8) * 0.1, rng.normal(size=8) * 0.1, rng.normal(size=6)]
    pol = NumpyMLPPolicy(w, b, "tanh")
    x = rng.normal(size=90)
    expect = np.clip(w[2] @ np.tanh(w[1] @ np.tanh(w[0] @ x + b[0]) + b[1]) + b[2], -1, 1)
    np.testing.assert_allclose(pol.predict(x)[0], expect, atol=1e-6)
    path = tmp_path / "p.npz"
    np.savez(path, n_layers=3, activation="tanh", obs_mean=np.zeros(90), obs_var=np.ones(90), clip_obs=10.0,
             eps=1e-8, config_json=json.dumps({"task": "figure8", "cost": "position", "seed": 0}),
             **{f"w{i}": wi for i, wi in enumerate(w)}, **{f"b{i}": bi for i, bi in enumerate(b)})
    ctrl = load_policy_npz(path)
    assert ctrl.name == "PPO" and ctrl.rate_hz == 50.0

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from hw_rehearse import rehearse
    r = rehearse("PID+g", gains_file="", task="figure8", speed=0.25, rate_hz=100.0, quiet=True)
    assert not r["aborted"] and r["ee_rmse_mm"] < 5.0 and r["max_cmd"] <= 1.0 + 1e-9


def test_model_feedforward_v2_anti_windup_and_observer_ff():
    """Opt-in VelocityModelFF v2 options (velocity-unit integral clamp, conditional
    anti-windup, derivative EMA filter, and observer feedforward) survive an unmodeled
    +2 kg payload at 0.25x speed without changing default behavior."""
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.model import PlantParams
    ref = figure_eight(speed=0.25)
    plant = PlantParams(extra_payload_kg=2.0)
    ctrl = make_controller(
        "PID+ModelFF (feasible ref)",
        dict(
            kp_base=29.0, kp_wrist=29.0,
            ki_base=76.0, ki_wrist=76.0,
            kd_base=1.1, kd_wrist=1.1,
            i_limit=0.15, kd_alpha=0.5, dist_ff=1.0,
            anti_windup=True, ki_in_vel_units=True,
            rate_hz=100.0, plan_w_ori=1e-4,
        ),
    )
    r = UREnv(plant=plant, mode="velocity", seed=0).run(ctrl, ref)
    assert not r.failed
    assert not r.constraint_speed.any() and not r.constraint_acceleration.any()
    assert tracking_metrics(r)["ee_rmse_mm"] < 0.5


def test_servo_acc_limited_is_recorded_plant_side():
    """The plant-side flag is set only when the servo's acceleration is actually clipped."""
    env = UREnv(plant=NOMINAL, mode="velocity")
    ref = figure_eight(speed=0.25)
    r = env.run(Zero(), ref)
    assert r.servo_acc_limited is not None and len(r.servo_acc_limited) == len(r.t)
    assert not r.servo_acc_limited.any()          # holding still never needs 40 rad/s^2

    class Kick(Controller):
        name = "kick"

        def act(self, obs, ref):
            return np.full(6, 2.0)                 # 2 rad/s step: 50 * 2 = 100 rad/s^2 > 40
    r = UREnv(plant=NOMINAL, mode="velocity").run(Kick(), ref)
    assert r.servo_acc_limited[:20].any()


def test_hardware_session_aborts_on_non_finite_values():
    """NaN compares False, so without an explicit check it would pass every guard and reach the arm."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "ros2/pid_gravity_control"))
    from pid_gravity_control.session import AbortRun, HardwareSession

    ref = figure_eight(speed=0.25)

    class Const(Controller):
        name = "const"
        output = "velocity"
        rate_hz = 100.0

        def __init__(self, u):
            self.u = u

        def act(self, obs, ref):
            return self.u

    ok = HardwareSession(Const(np.zeros(6)), ref, rate_hz=100.0)
    assert np.all(ok.step(0.0, ref.q[0], np.zeros(6), 0.01) == 0)
    for u in (np.array([np.nan, 0, 0, 0, 0, 0]), np.array([np.inf, 0, 0, 0, 0, 0]), np.zeros(5)):
        with pytest.raises(AbortRun):
            HardwareSession(Const(u), ref, rate_hz=100.0).step(0.0, ref.q[0], np.zeros(6), 0.01)
    bad_q = ref.q[0].copy()
    bad_q[2] = np.nan
    with pytest.raises(AbortRun):
        HardwareSession(Const(np.zeros(6)), ref, rate_hz=100.0).step(0.0, bad_q, np.zeros(6), 0.01)


def test_check_commit_blocks_env_files(tmp_path):
    import importlib.util as _u
    spec = _u.spec_from_file_location("check_commit", ROOT / "scripts/check_commit.py")
    cc = _u.module_from_spec(spec)
    spec.loader.exec_module(cc)
    for name in (".env", "x.env", ".env.local"):
        p = tmp_path / name
        p.write_text("A=1\n")
        assert cc.check([str(p)]), name


def test_sent_command_reaches_the_offset_observers():
    """On hardware the session's limit can change the command: MPC and the shared limiter must
    then predict with what was sent (notify_sent), not with their own output."""
    from ur7e_bench.controllers.factory import make_controller
    ref = figure_eight(speed=0.25)
    sent = np.full(6, 0.123)
    for name, params in (("MPC (feasible ref)", {"rate_hz": 100, "w_v": 0.1, "w_du": 1e-4, "dist_gain": 0.5,
                                                 "vel_limit": 0.95 * np.pi}),
                         ("PID+g", {"kp": 10.0, "ki": 1.0, "kd": 0.1, "i_limit": 0.1})):
        ctrl = make_controller(name, params)
        ctrl.reset(ref)
        from ur7e_bench.env import Obs as _Obs
        ctrl.act(_Obs(0.0, ref.q[0], np.zeros(6)), ref)
        ctrl.notify_sent(sent)
        if name.startswith("MPC"):
            assert np.allclose(ctrl.inner.u_prev, sent) and ctrl.inner.vel_limit == pytest.approx(0.95 * np.pi)
        else:
            assert np.allclose(ctrl.limiter.u_prev, sent)


def test_rl_env_feasible_ref_tracks_the_replanned_reference():
    """--feasible-ref: the policy sees and is guarded against the same re-planned joint reference
    as the '(feasible ref)' classical controllers; the cost stays on the task path."""
    from ur7e_bench.rl_env import URTrackingEnv
    env = URTrackingEnv(task="wrist", cost="pose", reward_mode="tracking", feasible_ref=True, seed=0)
    obs, _ = env.reset(options={"speed": 1.0})
    assert env.track is not env.ref and env.track.q.shape[1] == 6
    assert np.max(np.abs(env.track.qd)) < np.max(np.abs(env.ref.qd))   # raw wrist ref is infeasible
    obs, r, term, trunc, info = env.step(np.zeros(6))
    assert np.all(np.isfinite(obs)) and np.isfinite(r)
    with pytest.raises(ValueError):
        URTrackingEnv(feasible_ref=True, residual_base="PID+ModelFF (feasible ref)", residual_params={})


@pytest.mark.parametrize("interface", ["v1", "v2", "t1", "t2", "r100", "r250"])
@pytest.mark.parametrize("reward", ["shaped", "tracking", "exact"])
def test_ppo_discount_scaling_applies_only_to_rate_check_interfaces(interface, reward):
    """r100/r250 scale gamma and GAE lambda to the 50 Hz time horizon; every other interface keeps
    gamma = 0.98 (<= 50 Hz) / 0.99 (faster) for shaped/tracking, 1.0 for exact, and lambda = 0.95."""
    from ppo.train import experiment_config, parse_args
    from ur7e_bench.policy_interface import interface_spec
    config, _ = experiment_config(parse_args(["--interface", interface, "--reward", reward]), 0)
    rate = interface_spec(interface)["rate_hz"]
    if interface in ("r100", "r250"):
        gamma, lam = 0.98 ** (50.0 / rate), 0.95 ** (50.0 / rate)
    else:
        gamma, lam = (0.98 if rate <= 50 else 0.99), 0.95
    if reward == "exact":
        gamma = 1.0
    assert config["ppo"]["gamma"] == pytest.approx(gamma, abs=1e-15)
    assert config["ppo"]["gae_lambda"] == pytest.approx(lam, abs=1e-15)


HARDWARE_VELOCITY_NAMES = ("PID+g", "PID+g (feasible ref)", "VelPID+FF", "VelPID+FF (feasible ref)", "PID+ModelFF",
                           "PID+ModelFF (feasible ref)", "MPC (feasible ref)", "NMPC")


def _offset_observers(ctrl):
    """Objects whose u_prev an offset observer predicts with (limiter and/or MPC/NMPC itself)."""
    out = []
    if getattr(ctrl, "limiter", None) is not None:
        out.append(ctrl.limiter)
    try:
        ctrl.u_prev
        out.append(ctrl)
    except AttributeError:
        pass
    base = getattr(ctrl, "base", None)
    if base is not None:
        out += _offset_observers(base)
    return out


@pytest.mark.parametrize("name", HARDWARE_VELOCITY_NAMES)
def test_every_hardware_velocity_controller_observes_the_sent_command(name):
    """Every velocity controller the hardware node runs (built as the node builds it, seed-0 tuned
    gains, 100 Hz loop) has notify_sent, and it moves each offset observer's u_prev to the sent
    command. Plain NMPC is refused by the node's builder, so it is built by the bench factory."""
    import sys as _sys
    import types as _types
    _sys.path.insert(0, str(ROOT / "ros2/pid_gravity_control"))
    from pid_gravity_control.build import make_controller as node_make
    from ur7e_bench.controllers.factory import make_controller as factory_make
    from ur7e_bench.env import Obs as _Obs
    gains = ROOT / "results/tuned_gains_velocity_dr.json"
    log = _types.SimpleNamespace(info=lambda m: None, warn=lambda m: None)
    if name == "NMPC":
        import json as _json
        run = [r for r in _json.loads(gains.read_text())["controllers"][name] if r["seed"] == 0][0]
        ctrl = factory_make(name, dict(run["best_params"], rate_hz=100.0))
    else:
        ctrl = node_make(name, str(gains), 0, {}, 100.0, log)
    assert hasattr(ctrl, "notify_sent")
    ref = figure_eight(speed=0.25)
    ctrl.reset(ref)
    ctrl.act(_Obs(0.0, ref.q[0], np.zeros(6)), ref)
    observers = _offset_observers(ctrl)
    assert observers, name
    sent = np.full(6, 0.0123)
    assert not all(np.allclose(o.u_prev, sent) for o in observers)
    ctrl.notify_sent(sent)
    for o in observers:
        np.testing.assert_allclose(o.u_prev, sent)


def test_residual_policy_notify_sent_reaches_its_and_the_base_limiter():
    from ur7e_bench.controllers.factory import make_controller
    from ur7e_bench.controllers.learned import ResidualPolicyController
    from ur7e_bench.env import Obs as _Obs

    class Zero:
        def predict(self, o, deterministic=True):
            return np.zeros(6, np.float32), None

    ref = figure_eight(speed=0.25)
    for base_name in ("PID+g", "PID+ModelFF"):
        ctrl = ResidualPolicyController(make_controller(base_name, {"rate_hz": 100.0} if base_name == "PID+ModelFF"
                                                        else {"kp": 10.0, "ki": 1.0, "kd": 0.1, "i_limit": 0.1}),
                                        Zero())
        ctrl.reset(ref)
        ctrl.act(_Obs(0.0, ref.q[0], np.zeros(6)), ref)
        sent = np.full(6, -0.0321)
        ctrl.notify_sent(sent)
        np.testing.assert_allclose(ctrl.limiter.u_prev, sent)
        np.testing.assert_allclose(ctrl.base.limiter.u_prev, sent)


def test_hardware_session_notifies_the_previously_sent_command_before_each_decision():
    """The controller is told the command actually sent last (after the session's limits), right
    before its next decision; the first decision gets no notification."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "ros2/pid_gravity_control"))
    from pid_gravity_control.session import HardwareSession

    calls = []

    class Recorder(Controller):
        name = "recorder"
        output = "velocity"
        rate_hz = 50.0                    # decides every 2nd tick of the 100 Hz loop

        def act(self, obs, ref):
            calls.append(("act", obs.t))
            return np.full(6, 5.0)        # far above v_max / a_max: the session changes it

        def notify_sent(self, u):
            calls.append(("sent", np.asarray(u).copy()))

    ref = figure_eight(speed=0.25)
    s = HardwareSession(Recorder(), ref, rate_hz=100.0, v_max=1.0, a_max=3.0, error_abort=np.inf)
    sent = [s.step(0.01 * k, ref.q[0], np.zeros(6), 0.01) for k in range(5)]
    kinds = [c[0] for c in calls]
    assert kinds == ["act", "sent", "act", "sent", "act"]
    np.testing.assert_allclose(calls[1][1], sent[1])     # before the tick-2 decision: tick 1's command
    np.testing.assert_allclose(calls[3][1], sent[3])
    assert not np.allclose(calls[1][1], 5.0)


def test_numpy_policy_loader_tracks_the_feasible_reference_when_trained_on_it(tmp_path):
    """A .npz exported from a --feasible-ref PPO run loads wrapped in FeasibleReference, exactly
    as load_ppo does in simulation (same re-planned reference, same w_ori)."""
    import json
    from ur7e_bench.controllers.factory import FeasibleReference
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.controllers.numpy_policy import load_policy_npz
    rng = np.random.default_rng(1)
    w = [rng.normal(size=(8, 90)) * 0.1, rng.normal(size=(6, 8)) * 0.1]
    b = [np.zeros(8), np.zeros(6)]
    for feasible, lever, w_ori in ((True, 0.1, 0.01), (True, 0.0, 1e-4), (False, 0.1, None)):
        path = tmp_path / f"p_{feasible}_{lever}.npz"
        cfg = {"task": "wrist", "cost": "pose", "seed": 0, "feasible_ref": feasible,
               "weights": {"ori_lever_m": lever}}
        np.savez(path, n_layers=2, activation="tanh", obs_mean=np.zeros(90), obs_var=np.ones(90), clip_obs=10.0,
                 eps=1e-8, config_json=json.dumps(cfg),
                 **{f"w{i}": wi for i, wi in enumerate(w)}, **{f"b{i}": bi for i, bi in enumerate(b)})
        ctrl = load_policy_npz(path)
        assert ctrl.benchmark_config["feasible_ref"] is feasible
        if feasible:
            assert isinstance(ctrl, FeasibleReference) and isinstance(ctrl.inner, PolicyController)
            assert ctrl.w_ori == pytest.approx(w_ori) and ctrl.name == "PPO (feasible ref)"
        else:
            assert isinstance(ctrl, PolicyController)


def test_find_policy_dir_filters_and_refuses_ties(tmp_path):
    import importlib.util as _u
    import json
    spec = _u.spec_from_file_location("find_policy_dir", ROOT / "scripts/find_policy_dir.py")
    fp = _u.module_from_spec(spec)
    spec.loader.exec_module(fp)

    def make(rel, seeds, **cfg):
        d = tmp_path / rel
        d.mkdir(parents=True, exist_ok=True)
        for s in seeds:
            (d / f"ppo_seed{s}.zip").write_bytes(b"")
            (d / f"ppo_seed{s}_checkpoint.json").write_text(json.dumps({"config": dict(
                task="wrist", cost="pose", policy_interface="v1", reward_mode="tracking", **cfg)}))
    make("raw", [0, 1, 2], requested_transitions=3_000_000)
    make("feas_3m", [0, 1], feasible_ref=True, requested_transitions=3_000_000)
    make("feas_10m", [0, 1], feasible_ref=True, requested_transitions=10_000_000)
    make("checks/feas_more", [0, 1, 2, 3], feasible_ref=True, requested_transitions=3_000_000)
    assert fp.find("wrist", "pose", root=tmp_path) == (tmp_path / "raw", [0, 1, 2])
    assert fp.find("wrist", "pose", root=tmp_path, steps=10_000_000) is None
    assert fp.find("wrist", "pose", root=tmp_path, feasible_ref=True, steps=10_000_000) == (tmp_path / "feas_10m", [0, 1])
    with pytest.raises(fp.Ambiguous) as e:          # results/checks/ is skipped; two folders tie with 2 seeds
        fp.find("wrist", "pose", root=tmp_path, feasible_ref=True)
    assert sorted(d.name for d, _ in e.value.candidates) == ["feas_10m", "feas_3m"]


def test_figure8_tuck_is_the_benchmark_figure8_moved_to_the_tuck_pose():
    """Task figure8_tuck: same path shape, timing and tool-down orientation as figure8, but it
    starts at rest at the lab tuck pose (so the arm needs no staged move from tuck)."""
    from ur7e_bench.model import TUCK_Q, VELOCITY_LIMITS
    home, tuck = TASKS["figure8"](speed=0.25), TASKS["figure8_tuck"](speed=0.25)
    assert tuck.name == "figure8_tuck_x0.25"
    np.testing.assert_allclose(tuck.q[0], TUCK_Q, atol=1e-9)
    # like figure8 it ends at rest but not where it started (the speed ramps shorten the total phase):
    # the end is close enough to the start that the next run's own move to the start (<= 0.3 rad) brings it back
    assert np.abs(tuck.q[-1] - TUCK_Q).max() < 0.3
    assert not tuck.qd[0].any() and not tuck.qd[-1].any()
    np.testing.assert_allclose(tuck.t, home.t)
    np.testing.assert_allclose(tuck.p - tuck.p[0], home.p - home.p[0], atol=1e-12)
    assert np.abs(tuck.R[:, 2] - home.R[:, 2]).max() < 0.05          # tool points down at both
    assert np.all(np.abs(TASKS["figure8_tuck"](speed=1.0).qd).max(axis=0) < VELOCITY_LIMITS)
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    sid = m.site("tcp").id
    for k in range(0, len(tuck.t), 500):
        d.qpos[:] = tuck.q[k]
        mujoco.mj_kinematics(m, d)
        assert np.linalg.norm(d.site_xpos[sid] - tuck.p[k]) < 1e-6
