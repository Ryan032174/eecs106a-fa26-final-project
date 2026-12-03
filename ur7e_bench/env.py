"""Shared simulation environment.

Every controller runs through this one class, so all of them see the same plant,
the same references, the same command channel and the same limits.

Command modes (one switch, chosen per experiment, the same for every controller
being compared):

* "torque":     the controller outputs joint torque tau_cmd (gravity-free, like
                UR's direct_torque). The env adds gravity compensation computed
                from the *nominal* model (UR adds gravity from its own model),
                then clips to the joint torque limits.
* "position":   the controller outputs joint position targets q_target. A fixed
                500 Hz PD loop (+ nominal gravity compensation) turns them into
                torque. This approximates position-level interfaces; the PD
                gains are part of the interface, not of any controller.
* "velocity":   the controller outputs joint velocity commands qd_cmd, like UR
                speedj / RTDE velocity streaming on PolyScope 5.22 (no direct
                torque). UR's internal servo is modelled as: a transport delay,
                then a joint-acceleration demand a = clip(wv * (qd_cmd - qd)),
                realised through the nominal inverse dynamics (incl. gravity).
                So joints behave like first-order velocity loops; unmodeled
                payload/friction act as disturbances the servo only partly
                rejects. SERVO PARAMETERS ARE PLACEHOLDERS until identified
                from step tests on the real arm.

The physics runs at 1 kHz; the torque stream is updated at 500 Hz (UR's rate);
each controller decides at its own rate (`controller.rate_hz`), and its last
command is held in between. Results must be labelled with mode and rate.
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from .model import (
    NOMINAL, PHYSICS_DT, TORQUE_LIMITS, PlantParams, build_model, nominal_model,
)
from .references import Reference
from .metrics import MAX_STREAM_COST, stream_cost
from .constraints import (SERVO_ACC_LIMIT, SERVO_BANDWIDTH, VELOCITY_CMD_LIMIT,
                          VelocityConstraintMonitor)

STREAM_HZ = 500  # UR direct_torque / RTDE rate
SUBSTEPS = int(round(1.0 / (STREAM_HZ * PHYSICS_DT)))

# Fixed inner PD for "position" mode (per joint). Chosen once, not tuned
# against the benchmark; report alongside results.
INNER_KP = np.array([2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0])
INNER_KD = np.array([100.0, 100.0, 100.0, 25.0, 25.0, 25.0])

# Model of UR's internal velocity servo for "velocity" mode. PLACEHOLDERS:
# identify from velocity step responses on the lab UR7e.
# Joint-position sensor noise measured on the lab UR7e (Nov 23, 62 s at rest,
# /joint_states at 500 Hz): std 1.3-1.8e-5 rad per joint. Used by tuning, evaluation and RL.
MEASURED_JOINT_NOISE_STD = 1.5e-5

SERVO_DELAY_STEPS = 2       # transport delay in 2 ms stream steps (4 ms)
UNSAFE_JOINT_ERR = 0.5      # shared tracking-error guard, radians
# Torque mode: the robot's safety system protective-stops when a joint exceeds its speed
# limit (velocity commands are clipped instead). PLACEHOLDER: the rated 180 deg/s; the
# lab's safety configuration may set a lower limit (open question for staff).
PROTECTIVE_STOP_SPEED = np.pi


@dataclasses.dataclass
class Obs:
    t: float
    q: np.ndarray
    qd: np.ndarray


@dataclasses.dataclass
class Rollout:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    tau: np.ndarray          # pre-clipping command/servo torque, nominal gravity removed
    tcp: np.ndarray          # TCP position
    q_ref: np.ndarray
    tcp_ref: np.ndarray
    compute_s: np.ndarray    # controller wall time per decision
    saturated: np.ndarray    # bool per stream step: any joint at torque limit
    controller: str = ""
    mode: str = ""
    rate_hz: float = 0.0
    reference: str = ""
    tcp_R: np.ndarray | None = None      # (n, 3, 3) TCP orientation
    tcp_R_ref: np.ndarray | None = None  # (3, 3) target orientation, if the reference has one
    expected_stream_steps: int = 0
    failed: bool = False
    failure_reason: str = ""
    # One constraint report per decision, weighted by its actual held duration.
    constraint_speed: np.ndarray | None = None
    constraint_acceleration: np.ndarray | None = None
    decision_stream_steps: np.ndarray | None = None
    # Velocity interface, plant side: bool per stream step, True when the servo itself was at its
    # acceleration limit on any joint. Controller-independent, unlike the constraint monitor above
    # (which judges each command with an observer's estimate of the servo's state).
    servo_acc_limited: np.ndarray | None = None


class UREnv:
    def __init__(self, plant: PlantParams | None = None, mode: str = "torque",
                 sensor_noise_std: float = 0.0, seed: int = 0):
        assert mode in ("torque", "position", "velocity")
        self.mode = mode
        self.plant_params = plant or PlantParams()
        self.model = build_model(self.plant_params)
        self.data = mujoco.MjData(self.model)
        # Nominal model for the robot's own gravity compensation.
        self._nom = nominal_model(gravity=True)
        self._nom_d = mujoco.MjData(self._nom)
        self._tcp = self.model.site("tcp").id
        self.noise = sensor_noise_std
        self.rng = np.random.default_rng(seed)
        self._cmd_queue: list[np.ndarray] = []
        p = self.plant_params
        self._servo_bw = SERVO_BANDWIDTH * getattr(p, "servo_bandwidth_scale", 1.0)
        d = getattr(p, "servo_delay_steps", None)
        self._servo_delay = SERVO_DELAY_STEPS if d is None else int(d)

    # -- what the real UR does under direct_torque: add gravity from its model
    def _gravity_comp(self, q: np.ndarray) -> np.ndarray:
        self._nom_d.qpos[:] = q
        self._nom_d.qvel[:] = 0.0
        mujoco.mj_forward(self._nom, self._nom_d)
        return self._nom_d.qfrc_bias.copy()  # = g(q) at zero velocity

    def reset(self, q0: np.ndarray, qd0: np.ndarray | None = None) -> Obs:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = q0
        self.data.qvel[:] = 0.0 if qd0 is None else qd0
        mujoco.mj_forward(self.model, self.data)
        self._cmd_queue = []
        return self._obs()

    def _velocity_servo(self, qd_cmd: np.ndarray, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Total joint torque produced by the modelled UR velocity servo."""
        qd_cmd = np.clip(qd_cmd, -VELOCITY_CMD_LIMIT, VELOCITY_CMD_LIMIT)
        self._cmd_queue.append(qd_cmd)
        delayed = self._cmd_queue.pop(0) if len(self._cmd_queue) > self._servo_delay else np.zeros(6)
        a_raw = self._servo_bw * (delayed - qd)
        self._servo_acc_limited = bool(np.any(np.abs(a_raw) > SERVO_ACC_LIMIT))
        a = np.clip(a_raw, -SERVO_ACC_LIMIT, SERVO_ACC_LIMIT)
        self._nom_d.qpos[:] = q
        self._nom_d.qvel[:] = qd
        self._nom_d.qacc[:] = a
        mujoco.mj_inverse(self._nom, self._nom_d)
        return self._nom_d.qfrc_inverse.copy()  # includes gravity

    def _obs(self) -> Obs:
        q = self.data.qpos.copy()
        qd = self.data.qvel.copy()
        if self.noise > 0:
            q += self.rng.normal(0, self.noise, 6)
            qd += self.rng.normal(0, 10 * self.noise, 6)
        return Obs(self.data.time, q, qd)

    def _stream_step(self, command: np.ndarray) -> tuple[np.ndarray, bool]:
        """Apply one 2 ms torque-stream update. Returns (controller torque, saturated)."""
        q = self.data.qpos.copy()
        qd = self.data.qvel.copy()
        if self.mode == "velocity":
            tau = self._velocity_servo(command, q, qd)
            tau_ctrl = tau - self._gravity_comp(q)  # log servo torque excl. gravity
        else:
            if self.mode == "torque":
                tau_ctrl = command
            else:  # position targets through the fixed PD
                tau_ctrl = INNER_KP * (command - q) - INNER_KD * qd
            tau = tau_ctrl + self._gravity_comp(q)
        tau_clipped = np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)
        sat = bool(np.any(np.abs(tau) >= TORQUE_LIMITS))
        self.data.ctrl[:] = tau_clipped
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        return tau_ctrl, sat

    def sample_cost(self, ref, tau, previous_tau=None, ori_lever_m=0.0) -> float:
        """Score the just-completed stream sample using the logged torque convention."""
        i = ref.index(self.data.time)
        return float(stream_cost(
            self.data.site_xpos[self._tcp], ref.p[i], tau, previous_tau,
            tcp_R=self.data.site_xmat[self._tcp].reshape(3, 3), tcp_R_ref=ref.R,
            ori_lever_m=ori_lever_m,
        ))

    def check_failure(self, ref, cost, tracking_guard=True, joint_ref=None) -> str:
        """Identical failure policy for learned and classical controllers.

        joint_ref: the joint reference the controller is actually tracking, for the joint
        tracking-error guard (default ref). It differs from ref only for controllers that
        track a re-planned feasible joint reference of the same task-space path
        (controllers.factory.FeasibleReference); the cost always uses ref."""
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))
                and np.isfinite(cost)):
            return "nonfinite_state_or_cost"
        if self.mode == "torque" and np.any(np.abs(self.data.qvel) > PROTECTIVE_STOP_SPEED):
            return "joint_speed_limit"           # the robot's protective stop (torque interface)
        if not tracking_guard:
            return ""
        i = ref.index(self.data.time)
        jr = ref if joint_ref is None else joint_ref
        if np.max(np.abs(jr.q[jr.index(self.data.time)] - self.data.qpos)) > UNSAFE_JOINT_ERR:
            return "joint_tracking_error"
        if cost >= MAX_STREAM_COST:
            return "stream_cost_limit"
        return ""

    def run(self, controller, ref: Reference, perturb=None, *, ori_lever_m=0.0,
            tracking_guard=True) -> Rollout:
        """Run `ref`; perturb(env, t) may apply disturbances.

        tracking_guard=False is for calibration signals without a tracking
        reference, never for benchmark tuning, validation or evaluation.
        Nonfinite states and invalid commands are always failures.
        """
        import time as _time

        obs = self.reset(ref.q[0])
        controller.reset(ref)
        joint_ref = getattr(controller, "tracked_reference", None)
        n = int(round(ref.duration * STREAM_HZ))
        every = max(1, int(round(STREAM_HZ / controller.rate_hz)))
        if abs(STREAM_HZ / controller.rate_hz - every) > 1e-6:
            raise ValueError(f"decision rate {controller.rate_hz} Hz does not divide the {STREAM_HZ} Hz stream")
        log = {k: [] for k in ("t", "q", "qd", "tau", "tcp", "q_ref", "tcp_ref", "sat", "tcp_R", "acc_lim")}
        compute = []
        command = None
        previous_tau = None
        failure_reason = ""
        constraint_monitor = None if self.mode != "velocity" else VelocityConstraintMonitor(
            rate_hz=controller.rate_hz, dist_gain=getattr(controller, "dist_gain", 0.2),
            bandwidth=getattr(controller, "wv", SERVO_BANDWIDTH),
            speed_limit=getattr(controller, "vel_limit", VELOCITY_CMD_LIMIT),
            acceleration_limit=getattr(controller, "acc_limit", SERVO_ACC_LIMIT),
        )
        speed_violations, acceleration_violations, decision_steps = [], [], []
        for k in range(n):
            t = k / STREAM_HZ
            if k % every == 0:
                t0 = _time.perf_counter()
                command = np.asarray(controller.act(obs, ref), dtype=float)
                compute.append(_time.perf_counter() - t0)
                if command.shape != (6,) or not np.all(np.isfinite(command)):
                    failure_reason = "invalid_command"
                    break
                if self.mode == "velocity":
                    report = constraint_monitor.check(command, obs.qd, offset=getattr(controller, "delta", None))
                    speed_violations.append(report.speed)
                    acceleration_violations.append(report.acceleration)
                decision_steps.append(0)
            if perturb is not None:
                perturb(self, t)
            tau_ctrl, sat = self._stream_step(command)
            decision_steps[-1] += 1
            obs = self._obs()
            i = ref.index(self.data.time)
            log["t"].append(self.data.time)
            log["q"].append(self.data.qpos.copy())
            log["qd"].append(self.data.qvel.copy())
            log["tau"].append(tau_ctrl)
            log["tcp"].append(self.data.site_xpos[self._tcp].copy())
            log["q_ref"].append(ref.q[i])
            log["tcp_ref"].append(ref.p[i])
            log["tcp_R"].append(self.data.site_xmat[self._tcp].reshape(3, 3).copy())
            log["sat"].append(sat)
            log["acc_lim"].append(bool(getattr(self, "_servo_acc_limited", False)) if self.mode == "velocity" else False)
            cost = self.sample_cost(ref, tau_ctrl, previous_tau, ori_lever_m)
            previous_tau = tau_ctrl.copy()
            failure_reason = self.check_failure(ref, cost, tracking_guard, joint_ref)
            if failure_reason:
                break
        a = {k: np.array(v) for k, v in log.items()}
        for key, shape in {"q": (6,), "qd": (6,), "tau": (6,), "tcp": (3,),
                           "q_ref": (6,), "tcp_ref": (3,), "tcp_R": (3, 3)}.items():
            a[key] = a[key].reshape((-1, *shape))
        return Rollout(
            t=a["t"], q=a["q"], qd=a["qd"], tau=a["tau"], tcp=a["tcp"],
            q_ref=a["q_ref"], tcp_ref=a["tcp_ref"], compute_s=np.array(compute),
            saturated=a["sat"], controller=getattr(controller, "name", type(controller).__name__),
            mode=self.mode, rate_hz=controller.rate_hz, reference=ref.name,
            tcp_R=a["tcp_R"], tcp_R_ref=getattr(ref, "R", None),
            expected_stream_steps=n, failed=bool(failure_reason), failure_reason=failure_reason,
            constraint_speed=np.asarray(speed_violations, dtype=bool).reshape(-1, 6) if self.mode == "velocity" else None,
            constraint_acceleration=np.asarray(acceleration_violations, dtype=bool).reshape(-1, 6) if self.mode == "velocity" else None,
            decision_stream_steps=np.asarray(decision_steps, dtype=int),
            servo_acc_limited=a["acc_lim"].astype(bool) if self.mode == "velocity" else None,
        )
