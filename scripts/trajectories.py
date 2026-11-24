"""Task-space trajectory primitives and smooth circle sampling for the benchmark."""
# Based on the vasilysent repo
# https://github.com/vasilysent/rl-tracking/blob/main/src/ee_tracking/trajectories.py

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.spatial.transform import Rotation


def so3_exp(rotvec):
    """Rotation exponential using the project's existing SciPy dependency."""
    return Rotation.from_rotvec(np.asarray(rotvec, dtype=float)).as_matrix()


@dataclass
class CircleTrajectory:
    """Circle trajectory for the target frame.

    The target orientation is fixed. Only the position moves.

    The phase_offset changes the direction of motion around the circle while
    keeping offset(0) = 0.
    """

    T_base_vw: np.ndarray
    radius: float
    period: float
    plane: str = "yz"
    phase_offset: float = 0.0

    def rest_to_rest(self, n_periods=2.0, t_ramp=1.0, dt=0.001):
        """Sample complete circles with quintic speed ramps and fixed orientation.

        Each ramp contributes half its duration at cruise speed. Therefore
        duration = n_periods * period + t_ramp gives exactly n_periods turns.
        Return time, world positions and traversed phase (excluding phase_offset).
        """
        if (not all(np.isfinite(v) and v > 0 for v in (self.radius, self.period, n_periods, t_ramp, dt))
                or self.plane not in ("xy", "xz", "yz")):
            raise ValueError("circle parameters must be positive and finite, with a valid plane")
        duration = n_periods * self.period + t_ramp
        if duration < 2 * t_ramp or dt >= t_ramp:
            raise ValueError("circle duration must accommodate both ramps and a smaller sample interval")
        t = np.arange(0.0, duration + dt / 2, dt)

        def ramp(value):
            s = np.clip(value / t_ramp, 0.0, 1.0)
            return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5

        omega = 2 * np.pi / self.period
        rate = omega * ramp(t) * ramp(t[-1] - t)
        phase = np.r_[0.0, np.cumsum((rate[1:] + rate[:-1]) * np.diff(t) / 2)]
        phase *= 2 * np.pi * n_periods / phase[-1]
        origin = np.asarray(self.T_base_vw, dtype=float).reshape(4, 4)[:3, 3]
        p = np.array([origin + self.offset_and_velocity(phi / omega)[0] for phi in phase])
        return t, p, phase

    def phase(self, t: float) -> float:
        return 2.0 * np.pi * t / self.period + self.phase_offset

    def offset_and_velocity(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        theta = self.phase(t)
        theta0 = self.phase_offset
        omega = 2.0 * np.pi / self.period
        r = self.radius

        c = np.cos(theta)
        s = np.sin(theta)
        c0 = np.cos(theta0)
        s0 = np.sin(theta0)

        if self.plane == "xy":
            offset = np.array(
                [
                    r * (c - c0),
                    r * (s - s0),
                    0.0,
                ],
                dtype=float,
            )

            velocity = np.array(
                [
                    -r * omega * s,
                    r * omega * c,
                    0.0,
                ],
                dtype=float,
            )

        elif self.plane == "xz":
            offset = np.array(
                [
                    r * (c - c0),
                    0.0,
                    r * (s - s0),
                ],
                dtype=float,
            )

            velocity = np.array(
                [
                    -r * omega * s,
                    0.0,
                    r * omega * c,
                ],
                dtype=float,
            )

        elif self.plane == "yz":
            offset = np.array(
                [
                    0.0,
                    r * (c - c0),
                    r * (s - s0),
                ],
                dtype=float,
            )

            velocity = np.array(
                [
                    0.0,
                    -r * omega * s,
                    r * omega * c,
                ],
                dtype=float,
            )

        else:
            raise ValueError(f"Unknown circle plane: {self.plane!r}")

        return offset, velocity

    def acceleration(self, t: float) -> np.ndarray:
        """World-frame linear acceleration of the target (m/s^2).

        Exact time-derivative of ``offset_and_velocity``'s velocity: for a
        circle the centripetal acceleration points back at the centre,
        ``a = -omega^2 * (offset measured from the centre)``.
        """
        theta = self.phase(t)
        omega = 2.0 * np.pi / self.period
        r = self.radius

        ca = -r * omega**2 * np.cos(theta)   # along the first plane axis
        cb = -r * omega**2 * np.sin(theta)   # along the second plane axis

        if self.plane == "xy":
            return np.array([ca, cb, 0.0], dtype=float)
        if self.plane == "xz":
            return np.array([ca, 0.0, cb], dtype=float)
        if self.plane == "yz":
            return np.array([0.0, ca, cb], dtype=float)
        raise ValueError(f"Unknown circle plane: {self.plane!r}")

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        offset, velocity = self.offset_and_velocity(t)

        T_vw = np.asarray(self.T_base_vw, dtype=float).reshape(4, 4).copy()
        T_vw[:3, 3] += offset

        xi_v_0 = np.zeros(6, dtype=float)
        xi_v_0[3:] = velocity

        return T_vw, xi_v_0, self.phase(t)


@dataclass
class FigureEightTrajectory:
    """Figure-eight (Lissajous 1:2) trajectory for the target frame.

    Same interface and conventions as ``CircleTrajectory``: fixed orientation,
    moving position, ``offset(0) = 0`` so the target starts at the base pose,
    and ``xi_v_0`` carries the world-frame target velocity.

    In the trajectory plane with axes (a, b):

        a(theta) = size * sin(theta)
        b(theta) = size * sin(2 * theta)

    which traces a horizontal figure-eight crossing the centre at
    theta = 0, pi, 2pi. ``size`` is the half-extent along each axis (the
    analogue of the circle radius); ``period`` is the time for one full eight.
    """

    T_base_vw: np.ndarray
    size: float
    period: float
    plane: str = "yz"
    phase_offset: float = 0.0

    def phase(self, t: float) -> float:
        return 2.0 * np.pi * t / self.period + self.phase_offset

    def offset_and_velocity(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        theta = self.phase(t)
        theta0 = self.phase_offset
        omega = 2.0 * np.pi / self.period
        s = self.size

        # Subtract the value at t=0 so offset(0) = 0 (target starts at base pose).
        a = s * (np.sin(theta) - np.sin(theta0))
        b = s * (np.sin(2.0 * theta) - np.sin(2.0 * theta0))

        da = s * omega * np.cos(theta)
        db = s * 2.0 * omega * np.cos(2.0 * theta)

        if self.plane == "xy":
            offset = np.array([a, b, 0.0], dtype=float)
            velocity = np.array([da, db, 0.0], dtype=float)
        elif self.plane == "xz":
            offset = np.array([a, 0.0, b], dtype=float)
            velocity = np.array([da, 0.0, db], dtype=float)
        elif self.plane == "yz":
            offset = np.array([0.0, a, b], dtype=float)
            velocity = np.array([0.0, da, db], dtype=float)
        else:
            raise ValueError(f"Unknown figure-eight plane: {self.plane!r}")

        return offset, velocity

    def acceleration(self, t: float) -> np.ndarray:
        """World-frame linear acceleration of the target (m/s^2).

        Exact time-derivative of ``offset_and_velocity``'s velocity. The
        cross axis (the ``sin(2 theta)`` lobe axis) carries 4x the slow axis's
        peak acceleration, which is the hardest part of the eight to track.
        """
        theta = self.phase(t)
        omega = 2.0 * np.pi / self.period
        s = self.size

        dda = -s * omega**2 * np.sin(theta)            # slow (first) plane axis
        ddb = -4.0 * s * omega**2 * np.sin(2.0 * theta)  # fast (second) plane axis

        if self.plane == "xy":
            return np.array([dda, ddb, 0.0], dtype=float)
        if self.plane == "xz":
            return np.array([dda, 0.0, ddb], dtype=float)
        if self.plane == "yz":
            return np.array([0.0, dda, ddb], dtype=float)
        raise ValueError(f"Unknown figure-eight plane: {self.plane!r}")

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        offset, velocity = self.offset_and_velocity(t)

        T_vw = np.asarray(self.T_base_vw, dtype=float).reshape(4, 4).copy()
        T_vw[:3, 3] += offset

        xi_v_0 = np.zeros(6, dtype=float)
        xi_v_0[3:] = velocity

        return T_vw, xi_v_0, self.phase(t)


@dataclass
class RotatingTarget:
    """Add a time-varying orientation on top of any position trajectory.

    Wraps a ``base`` trajectory (which supplies the moving position and a fixed
    orientation R_base) and spins the target frame about a fixed world axis:

        phi(t)  = amplitude * sin(2 pi t / rot_period)
        R(t)    = exp([axis] phi(t)) @ R_base

    The origin follows the base path, so this is a full SE(3) target. The twist
    is the correct spatial screw twist (matching jacobian_se3_site):

        omega = axis * phi_dot
        v     = p_dot - omega x p      (p_dot from the base's linear twist)

    Linear acceleration (used by the observation) is unchanged from the base.
    """

    base: object
    axis: np.ndarray
    amplitude: float
    rot_period: float

    def __post_init__(self) -> None:
        axis = np.asarray(self.axis, dtype=float).reshape(3)
        n = np.linalg.norm(axis)
        self.axis = axis / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])
        self.R_base = np.asarray(self.base.T_base_vw, dtype=float).reshape(4, 4)[:3, :3].copy()
        self.wr = 2.0 * np.pi / self.rot_period

    @property
    def period(self) -> float:
        return self.base.period

    @property
    def plane(self) -> str:
        return getattr(self.base, "plane", "rotating")

    def acceleration(self, t: float) -> np.ndarray:
        return self.base.acceleration(t)

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        T_base, xi_base, phase = self.base.evaluate(t)
        p = T_base[:3, 3]
        p_dot = xi_base[3:]                       # base has omega=0, so v_spatial = p_dot

        phi = self.amplitude * np.sin(self.wr * t)
        phi_dot = self.amplitude * self.wr * np.cos(self.wr * t)
        omega = self.axis * phi_dot

        T_vw = T_base.copy()
        T_vw[:3, :3] = so3_exp(self.axis * phi) @ self.R_base

        xi_v_0 = np.empty(6, dtype=float)
        xi_v_0[:3] = omega
        xi_v_0[3:] = p_dot - np.cross(omega, p)
        return T_vw, xi_v_0, phase
