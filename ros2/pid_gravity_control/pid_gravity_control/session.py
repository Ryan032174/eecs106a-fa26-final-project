"""Hardware tracking session: any ur7e_bench controller + the shared safety layer.

ROS-free, so it can be tested without a robot. The node feeds it joint states
and publishes what it returns. The safety layer is the same for every
controller (fairness rule "same interface"):

* Lab 7's speed cap: scale the whole command so max |qd_cmd| <= v_max (keeps direction),
* per-joint command rate limit a_max,
* abort on tracking error, joint box, or a loop that keeps running late,
* abort on a non-finite joint reading or controller output (NaN compares False, so it would
  otherwise pass every check above and reach the arm).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINT_LOW = np.array([-2 * np.pi, -2 * np.pi, -np.pi, -2 * np.pi, -2 * np.pi, -2 * np.pi])
JOINT_HIGH = -JOINT_LOW


class AbortRun(RuntimeError):
    """A safety check failed; the caller must stop the robot."""


@dataclass
class Obs:
    """Same fields as ur7e_bench.env.Obs."""

    t: float
    q: np.ndarray
    qd: np.ndarray


class HardwareSession:
    def __init__(self, controller, ref, *, rate_hz: float = 125.0, v_max: float = 1.0,
                 a_max: float = 3.0, error_abort: float = 0.15, hold_s: float = 1.0,
                 max_late_steps: int = 10):
        if getattr(controller, "output", "velocity") != "velocity":
            raise ValueError("the lab UR7e (PolyScope 5.22) only takes velocity commands")
        self.ctrl, self.ref = controller, ref
        self.rate_hz = float(rate_hz)
        self.period = 1.0 / self.rate_hz
        # Decide at the controller's own rate and hold in between, like UREnv.run.
        self.every = max(1, int(round(self.rate_hz / float(controller.rate_hz))))
        self.v_max, self.a_max = float(v_max), float(a_max)
        self.error_abort = float(error_abort)
        self.hold_s = float(hold_s)
        self.max_late_steps = int(max_late_steps)
        self.late_steps = 0
        self.k = 0
        self.raw = np.zeros(6)
        self.prev = np.zeros(6)
        self.log = {key: [] for key in ("t", "dt", "q", "qd", "q_ref", "cmd", "raw", "compute_s")}
        controller.reset(ref)

    @property
    def total_time(self) -> float:
        return self.ref.duration + self.hold_s

    def done(self, t: float) -> bool:
        return t >= self.total_time

    def limit(self, u: np.ndarray, dt: float) -> np.ndarray:
        peak = float(np.max(np.abs(u)))
        if peak > self.v_max:
            u = u * (self.v_max / peak)
        step = self.a_max * dt
        return self.prev + np.clip(u - self.prev, -step, step)

    def step(self, t: float, q, qd, dt: float) -> np.ndarray:
        import time as _time

        q, qd = np.asarray(q, float), np.asarray(qd, float)
        if q.shape != (6,) or qd.shape != (6,) or not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd))):
            raise AbortRun("non-finite or malformed joint state")
        q_ref = self.ref.at(t)[0]
        err = float(np.max(np.abs(q_ref - q)))
        if err > self.error_abort:
            raise AbortRun(f"tracking error {err:.3f} rad > {self.error_abort} rad")
        if np.any(q < JOINT_LOW) or np.any(q > JOINT_HIGH):
            raise AbortRun("joint outside the allowed box")
        if dt > 2.5 * self.period:
            self.late_steps += 1
            if self.late_steps > self.max_late_steps:
                raise AbortRun(f"control loop late too often (last dt {1e3 * dt:.1f} ms)")

        c = 0.0
        decided = self.k % self.every == 0
        if decided and self.k > 0 and hasattr(self.ctrl, "notify_sent"):
            # the controller's offset observers (MPC/NMPC, shared limiter, PID+ModelFF, residual) must
            # predict with the command the arm actually got last, not their own output, when this
            # session's limit changed it; told right before each decision, so a controller deciding
            # slower than this loop sees the last command really sent, not its decision tick's
            self.ctrl.notify_sent(self.prev)
        if decided:
            t0 = _time.perf_counter()
            raw = np.asarray(self.ctrl.act(Obs(t, q, qd), self.ref), dtype=float)
            c = _time.perf_counter() - t0
            if raw.shape != (6,) or not np.all(np.isfinite(raw)):
                raise AbortRun(f"controller returned a non-finite or malformed command: {raw}")
            self.raw = raw
        self.k += 1
        u = self.limit(self.raw, min(dt, 2.5 * self.period))
        self.prev = u.copy()
        for key, val in (("t", t), ("dt", dt), ("q", q), ("qd", qd), ("q_ref", q_ref),
                         ("cmd", u), ("raw", self.raw.copy()), ("compute_s", c)):
            self.log[key].append(val)
        return u

    def arrays(self) -> dict[str, np.ndarray]:
        out = {k: np.asarray(v) for k, v in self.log.items()}
        out["qd_cmd"] = out["cmd"]
        return out
