"""Hardware-side logic for the lab UR7e, kept free of ROS so it can be unit-tested.

The ROS 2 scripts (scripts/hw_record.py, scripts/hw_step_test.py) are thin wrappers
around this module. Nothing here imports rclpy, MuJoCo or SciPy, so it also runs
inside the lab's ros2 container with only NumPy.

Facts it relies on (from the course code and the Nov 23 lab session):
* /joint_states arrives at ~500 Hz, with joints in an arbitrary order: always reorder
  by name (JOINT_ORDER is the order used everywhere else in this repo).
* Velocity commands go to /forward_velocity_controller/commands as a
  std_msgs/Float64MultiArray in JOINT_ORDER (Lab 7). The controller holds the last
  command until a new one arrives.
* The class's Lab 7 code caps joint speed at 1 rad/s; HARD_SPEED_CAP enforces that
  here no matter what a plan or a command-line flag says.

Step-test safety (StepTestRunner):
* plans are validated before anything moves: one joint only, |cmd| <= max_speed,
  bounded duration, and a net displacement close to zero;
* while running, the commanded joint must stay within max_excursion of where it
  started, and joint states must keep arriving (stale_s); otherwise the runner
  aborts and commands zero;
* after the plan ends, the runner commands zero for a short settle period.
"""
from __future__ import annotations

import csv
import dataclasses

import numpy as np

JOINT_ORDER = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
VELOCITY_TOPIC = "/forward_velocity_controller/commands"
VELOCITY_CONTROLLER = "forward_velocity_controller"
TRAJECTORY_CONTROLLER = "scaled_joint_trajectory_controller"
HARD_SPEED_CAP = 1.0      # rad/s, the course's Lab 7 cap; never exceeded


class PlanError(ValueError):
    """The step-test plan is unsafe or malformed; nothing was sent."""


def reorder(names, values) -> np.ndarray:
    """Values from a JointState message, reordered to JOINT_ORDER (raises if a joint is missing)."""
    lookup = dict(zip(names, values))
    missing = [n for n in JOINT_ORDER if n not in lookup]
    if missing:
        raise KeyError(f"joint_states is missing {missing}")
    return np.array([float(lookup[n]) for n in JOINT_ORDER])


@dataclasses.dataclass(frozen=True)
class StepLimits:
    max_speed: float = 0.4        # rad/s, largest allowed command (<= HARD_SPEED_CAP)
    max_excursion: float = 0.5    # rad, how far the tested joint may move from its start
    max_net_motion: float = 0.05  # rad, |integral of the plan| must stay below this
    max_duration: float = 60.0    # s
    stale_s: float = 0.1          # s without joint states -> abort
    settle_s: float = 1.0         # s of zero command after the plan

    def __post_init__(self):
        if not 0.0 < self.max_speed <= HARD_SPEED_CAP:
            raise PlanError(f"max_speed must be in (0, {HARD_SPEED_CAP}] rad/s")


def load_plan(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a plan written by `servo_id.py plan` (columns t, cmd1..cmd6)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 7:
        raise PlanError(f"{path}: expected 7 columns (t, cmd1..cmd6), got {data.shape[1]}")
    return data[:, 0], data[:, 1:7]


def validate_plan(t: np.ndarray, cmd: np.ndarray, limits: StepLimits) -> int:
    """Check a plan before anything moves. Returns the index of the single tested joint."""
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise PlanError("plan times must be strictly increasing")
    if t[-1] - t[0] > limits.max_duration:
        raise PlanError(f"plan lasts {t[-1] - t[0]:.1f} s > {limits.max_duration} s")
    active = [j for j in range(6) if np.abs(cmd[:, j]).max() > 0]
    if len(active) != 1:
        raise PlanError(f"plan must move exactly one joint, moves {len(active)}")
    j = active[0]
    peak = float(np.abs(cmd[:, j]).max())
    if peak > limits.max_speed + 1e-9:
        raise PlanError(f"plan peak {peak:.3f} rad/s > allowed {limits.max_speed} rad/s")
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2]))
    net = float(np.sum(cmd[:, j] * dt))
    if abs(net) > limits.max_net_motion:
        raise PlanError(f"plan net displacement {net:.3f} rad > {limits.max_net_motion} rad")
    if abs(cmd[0, j]) > 0 or abs(cmd[-1, j]) > 0:
        raise PlanError("plan must start and end with a zero command")
    return j


class StepTestRunner:
    """Pure state machine: feed it each joint-state sample, it returns the command to send.

    Call `step(t, q, qd)` with the time since start [s] and the reordered joint state.
    Returns the 6-vector to publish. `status` is "running", "settling", "done" or
    "aborted: <reason>"; once not running, the command is always zero.
    """

    def __init__(self, t_plan, cmd_plan, limits: StepLimits = StepLimits()):
        self.t_plan = np.asarray(t_plan, dtype=float) - float(t_plan[0])
        self.cmd_plan = np.asarray(cmd_plan, dtype=float)
        self.limits = limits
        self.joint = validate_plan(self.t_plan, self.cmd_plan, limits)
        self.q0 = None
        self.t_last = None
        self.status = "running"
        self.rows = []            # logged rows: t, cmd1..6, qd1..6, q1..6

    def command_at(self, t: float) -> np.ndarray:
        """Piecewise-constant plan lookup (zero outside the plan)."""
        if t < 0 or t > self.t_plan[-1]:
            return np.zeros(6)
        k = int(np.searchsorted(self.t_plan, t, side="right") - 1)
        return self.cmd_plan[max(k, 0)].copy()

    def abort(self, reason: str):
        if not self.status.startswith("aborted"):
            self.status = f"aborted: {reason}"

    def check_stale(self, t_now: float):
        """Call from a timer: aborts if joint states stopped arriving."""
        if self.t_last is not None and t_now - self.t_last > self.limits.stale_s:
            self.abort(f"no joint states for {t_now - self.t_last:.3f} s")

    def step(self, t: float, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        qd = np.asarray(qd, dtype=float)
        if self.q0 is None:
            self.q0 = q.copy()
        if self.t_last is not None and t - self.t_last > self.limits.stale_s:
            self.abort(f"gap of {t - self.t_last:.3f} s between joint states")
        self.t_last = t
        if abs(q[self.joint] - self.q0[self.joint]) > self.limits.max_excursion:
            self.abort(f"joint {self.joint} moved {q[self.joint] - self.q0[self.joint]:+.3f} rad from start")
        other = [k for k in range(6) if k != self.joint]
        if np.max(np.abs(q[other] - self.q0[other])) > 0.05:
            self.abort("a joint that should stay still moved more than 0.05 rad")

        if self.status == "running":
            u = self.command_at(t)
            if t > self.t_plan[-1]:
                self.status = "settling"
        else:
            u = np.zeros(6)
        if self.status == "settling" and t > self.t_plan[-1] + self.limits.settle_s:
            self.status = "done"
        u = np.clip(u, -min(self.limits.max_speed, HARD_SPEED_CAP), min(self.limits.max_speed, HARD_SPEED_CAP))
        self.rows.append(np.concatenate([[t], u, qd, q]))
        return u


LOG_HEADER = (["t"] + [f"cmd{i + 1}" for i in range(6)] + [f"qd{i + 1}" for i in range(6)]
              + [f"q{i + 1}" for i in range(6)])
STATE_HEADER = (["t"] + [f"q{i + 1}" for i in range(6)] + [f"qd{i + 1}" for i in range(6)]
                + [f"effort{i + 1}" for i in range(6)])


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.9g}" for x in r])