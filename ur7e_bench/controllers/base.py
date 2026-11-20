"""Common controller interface.

A controller is any object with:
    name: str
    rate_hz: float            decision rate (the env holds the command between decisions)
    output: "torque" | "position"   must match the env mode
    reset(ref) -> None
    act(obs, ref) -> np.ndarray (6,)

Information rules (fairness):
* Controllers may read obs.t, obs.q, obs.qd and the shared Reference
  (ref.at(t) and ref.preview(t, H, step) with the agreed horizon H).
* Model-based controllers may use only the *nominal* model (model.nominal_model),
  never the plant parameters.
* Torque outputs must be gravity-free: the robot (and the env) adds gravity.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..model import nominal_model


class Controller:
    name = "controller"
    rate_hz = 500.0
    output = "torque"

    def reset(self, ref) -> None:
        pass

    def act(self, obs, ref) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class NominalDynamics:
    """Gravity-free inverse dynamics of the nominal model:
    tau = M(q) qdd + C(q, qd) qd   (armature included, gravity excluded),
    matching what must be sent through UR's direct_torque."""

    def __init__(self):
        self.m = nominal_model(gravity=False)
        self.d = mujoco.MjData(self.m)

    def inverse(self, q, qd, qdd) -> np.ndarray:
        self.d.qpos[:] = q
        self.d.qvel[:] = qd
        self.d.qacc[:] = qdd
        mujoco.mj_inverse(self.m, self.d)
        return self.d.qfrc_inverse.copy()

    def mass_matrix(self, q) -> np.ndarray:
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        M = np.zeros((6, 6))
        mujoco.mj_fullM(self.m, self.d, M)  # MuJoCo >= 4 signature
        return M
