"""Build controllers from tuned parameters (one place for tune, evaluate, view).

Velocity interface (mode="velocity", the hardware path) names:
* "VelPID+FF", "PID+g", "MPC", "NMPC" - track the task's own joint reference (IK of the path).
  PID+g is the Lab 7 joint PID with derivative term and bounded integral (pid_gravity.py);
  PID+ModelFF adds delay preview and servo-lag inversion to the feedforward (model_ff.py).
* VelPID+FF and PID+g run behind the shared servo limiter (limiter.Limited), the same
  speed/servo-acceleration box MPC's QP enforces, so all velocity controllers face the
  shared constraints on equal terms.
* "VelPID+FF (feasible ref)", "PID+g (feasible ref)", "MPC (feasible ref)" - the same controllers tracking a
  joint reference re-planned offline to respect joint speed/acceleration limits
  (references.feasible_joint_reference). This is the standard way to apply a
  joint-space controller to a path whose IK reference is infeasible; the task and its
  evaluation (task-space error vs the original path) are unchanged.

Torque interface (mode="torque", simulation only: needs PolyScope >= 5.23) names:
* "PID+FF", "PID+g", "CTC", "MPC", "NMPC" (controllers.classical, pid_gravity, torque_mpc)
* "PID+FF (feasible ref)", "PID+g (feasible ref)", "CTC (feasible ref)", "MPC (feasible ref)".

Parameter conventions (as stored in results/tuned_gains_*.json):
* per-joint PID gains: kp1..kp6, ki1..ki6 (scalar kp/ki still accepted);
* MPC/NMPC rate_hz: the horizon follows from the shared preview window
  (PREVIEW_S, the same lookahead the RL policy gets);
* plan_w_ori: the feasible planner's orientation weight (set from the cost, not tuned).
"""
from __future__ import annotations

import numpy as np

from ..references import feasible_joint_reference
from .base import Controller
from .classical import VelocityPIDFeedforward
from .mpc import VelocityMPC
from .classical import ComputedTorque, PIDFeedforward
from .limiter import Limited
from .model_ff import VelocityModelFF
from .nmpc import TaskSpaceNMPC
from .pid_gravity import TorquePIDGravity, VelocityPIDGravity
from .torque_mpc import TorqueMPC, TorqueNMPC

PREVIEW_S = 0.2                      # lookahead window shared by MPC, NMPC and RL (10 steps at 50 Hz)
FEASIBLE = " (feasible ref)"
CLASSES = {"VelPID+FF": VelocityPIDFeedforward, "PID+g": VelocityPIDGravity, "PID+ModelFF": VelocityModelFF,
           "MPC": VelocityMPC, "NMPC": TaskSpaceNMPC}
NAMES = ["VelPID+FF", "PID+g", "PID+ModelFF", "MPC", "NMPC", "VelPID+FF" + FEASIBLE, "PID+g" + FEASIBLE,
         "PID+ModelFF" + FEASIBLE, "MPC" + FEASIBLE]
TORQUE_CLASSES = {"PID+FF": PIDFeedforward, "PID+g": TorquePIDGravity, "CTC": ComputedTorque,
                  "MPC": TorqueMPC, "NMPC": TorqueNMPC}
TORQUE_NAMES = ["PID+FF", "PID+g", "CTC", "MPC", "NMPC", "PID+FF" + FEASIBLE, "PID+g" + FEASIBLE,
                "CTC" + FEASIBLE, "MPC" + FEASIBLE]
# Velocity PIDs get the shared servo limiter (limiter.py): the same speed/acceleration box
# MPC's QP enforces. PID+ModelFF has the identical limiter built in; MPC/NMPC constrain
# their own commands.
LIMITED = ("VelPID+FF", "PID+g")
MODES = {"velocity": (CLASSES, NAMES), "torque": (TORQUE_CLASSES, TORQUE_NAMES)}

_PLAN_CACHE: dict = {}


def planned_reference(ref, w_ori: float):
    """Feasible joint reference for ref (cached: re-planning costs ~1-2 s per reference)."""
    key = (ref.name, len(ref.t), float(ref.t[-1]), round(float(w_ori), 12))
    if key not in _PLAN_CACHE:
        _PLAN_CACHE[key] = feasible_joint_reference(ref, w_ori=w_ori)
    return _PLAN_CACHE[key]


class FeasibleReference(Controller):
    """Wraps a joint-space controller so it tracks the feasible re-planned joint reference."""

    def __init__(self, inner: Controller, w_ori: float):
        self.inner, self.w_ori = inner, w_ori
        self.name = inner.name + FEASIBLE
        self.rate_hz = inner.rate_hz
        self.output = inner.output

    def reset(self, ref):
        self.plan = planned_reference(ref, self.w_ori)
        self.inner.reset(self.plan)

    @property
    def tracked_reference(self):
        """The joint reference actually tracked (UREnv's joint-error guard checks against it)."""
        return getattr(self, "plan", None)

    def act(self, obs, ref):
        return self.inner.act(obs, self.plan)

    def __getattr__(self, attr):
        # Forward controller internals (dist_gain, delta, vel_limit, ...) that UREnv's
        # constraint monitor reads from the controller.
        if attr == "inner":
            raise AttributeError(attr)
        return getattr(self.inner, attr)


def make_controller(name: str, params: dict, mode: str = "velocity") -> Controller:
    classes, names = MODES[mode]
    if name not in names:
        raise KeyError(f"unknown {mode} controller {name!r}; known: {names}")
    base = name.replace(FEASIBLE, "")
    p = dict(params)
    w_ori = p.pop("plan_w_ori", 1e-2)
    for key in ("kp", "ki", "kd"):
        if f"{key}1" in p:
            p[key] = np.array([p.pop(f"{key}{j + 1}") for j in range(6)])
        elif f"{key}_base" in p and f"{key}_wrist" in p:
            bv, wv = p.pop(f"{key}_base"), p.pop(f"{key}_wrist")
            p[key] = np.array([bv, bv, bv, wv, wv, wv])
    if base in ("MPC", "NMPC") and "rate_hz" in p:
        p["rate_hz"] = float(p["rate_hz"])
        p["horizon"] = int(round(PREVIEW_S * p["rate_hz"]))
    ctrl = classes[base](**p)
    if name.endswith(FEASIBLE):
        ctrl = FeasibleReference(ctrl, w_ori)
    if mode == "velocity" and base in LIMITED:
        ctrl = Limited(ctrl)
    return ctrl
