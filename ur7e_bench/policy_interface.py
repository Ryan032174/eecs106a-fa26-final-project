"""Original policy observations and residual-velocity actions, without simulator dependencies."""
import numpy as np

CONTROL_HZ = 50.0
ACTION_SCALE = 0.5  # rad/s
PREVIEW_H = 10
PREVIEW_DT = 1.0 / CONTROL_HZ   # the 0.2 s preview window is the same for every interface

# Policy interfaces. "v1" is the original (checkpoints before Nov 26 use it).
# "v2" gives the policy what every classical velocity controller has: an integral of the
# joint error (so it can remove steady offsets from payload/friction/servo-gain error),
# and decides at 100 Hz instead of holding each command (incl. feedforward) for 20 ms.
# Integral features: I = clip(sum (q_ref - q) dt, +-INTEGRAL_LIMIT), fed as I / INTEGRAL_LIMIT.
INTEGRAL_LIMIT = 0.05   # rad s (PID+ModelFF's default clamp)
# "t1" is the torque-interface version of v2 (same 96 observations, 100 Hz decisions): the
# policy's action is a joint torque added to the gravity-free nominal inverse dynamics of the
# reference (torque_command), the torque analogue of velocity PPO's qd_ref + correction and of
# the feedforward every classical torque controller uses. The env/robot adds gravity.
TORQUE_ACTION_SCALE = np.array([30.0, 30.0, 30.0, 5.6, 5.6, 5.6])   # N m per unit action (20 % of the limits)
# "t2": torque interface with PD-target actions, the standard action space of torque-level RL
# (e.g. legged locomotion): the policy shifts the joint position target by PD_TARGET_SCALE * a
# and a FIXED, untuned joint PD turns it into torque on top of the same feedforward:
#   tau = ID(q_ref, qd_ref, qdd_ref) + KP (q_ref + s a - q) + KD (qd_ref - qd).
# The fixed PD makes this partly model-based (like PPO residual), and is reported as such.
PD_TARGET_SCALE = 0.02                                               # rad per unit action
PD_KP = np.array([1000.0, 1000.0, 1000.0, 200.0, 200.0, 200.0])      # N m / rad
PD_KD = np.array([60.0, 60.0, 60.0, 12.0, 12.0, 12.0])               # N m s / rad
INTERFACES = {"v1": dict(rate_hz=50.0, integral=False, obs_dim=90, output="velocity"),
              "v2": dict(rate_hz=100.0, integral=True, obs_dim=96, output="velocity"),
              # rate check: v1 exactly (same 90 observations, no integral, same 0.2 s preview),
              # deciding at 100 / 250 Hz instead of 50, so only the decision rate changes
              "r100": dict(rate_hz=100.0, integral=False, obs_dim=90, output="velocity"),
              "r250": dict(rate_hz=250.0, integral=False, obs_dim=90, output="velocity"),
              "t1": dict(rate_hz=100.0, integral=True, obs_dim=96, output="torque"),
              "t2": dict(rate_hz=100.0, integral=True, obs_dim=96, output="torque", pd_target=True)}


def interface_spec(version: str) -> dict:
    if version not in INTERFACES:
        raise ValueError(f"unknown policy interface {version!r}; known: {sorted(INTERFACES)}")
    return INTERFACES[version]


def update_integral(integ, q, t, ref, dt):
    """One decision's integral update (identical in training env and evaluation controller)."""
    q_r, _, _ = ref.at(t)
    return np.clip(integ + (q_r - q) * dt, -INTEGRAL_LIMIT, INTEGRAL_LIMIT)


def build_obs(q, qd, t, ref, prev_action, integ=None) -> np.ndarray:
    """v1: the original 90 float32 features in their exact order. v2 appends 6 integral features."""
    q_r, qd_r, _ = ref.at(t)
    q_prev, _ = ref.preview(t, PREVIEW_H, PREVIEW_DT)
    parts = [q_r - q, qd_r - qd, q, qd, (q_prev - q).ravel(), prev_action]
    if integ is not None:
        parts.append(np.asarray(integ, float) / INTEGRAL_LIMIT)
    return np.concatenate(parts).astype(np.float32)


def clip_action(action):
    a = np.asarray(action, dtype=float)
    if a.shape != (6,):
        raise ValueError("expected six residual actions")
    # Invalid values must reach the common failure guard, not turn into valid
    # commands when np.clip maps +/-infinity to +/-1.
    return np.clip(a, -1.0, 1.0) if np.all(np.isfinite(a)) else a.copy()


def velocity_command(action, t, ref):
    """Hold the resulting full command until the next policy decision."""
    return ref.at(t)[1] + ACTION_SCALE * clip_action(action)


def torque_command(action, t, ref, dynamics, q=None, qd=None, pd_target=False):
    """Torque interface. "t1": gravity-free nominal inverse dynamics along the reference plus
    TORQUE_ACTION_SCALE * action. "t2" (pd_target): the same feedforward plus the fixed joint PD
    towards q_ref + PD_TARGET_SCALE * action (needs the measured q, qd). Held until the next
    decision. `dynamics` is a controllers.base.NominalDynamics (nominal model only)."""
    q_r, qd_r, qdd_r = ref.at(t)
    a = clip_action(action)
    ff = dynamics.inverse(q_r, qd_r, qdd_r)
    if pd_target:
        return ff + PD_KP * (q_r + PD_TARGET_SCALE * a - q) + PD_KD * (qd_r - qd)
    return ff + TORQUE_ACTION_SCALE * a
