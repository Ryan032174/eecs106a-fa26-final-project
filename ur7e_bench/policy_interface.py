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
INTERFACES = {"v1": dict(rate_hz=50.0, integral=False, obs_dim=90, output="velocity"),
              "v2": dict(rate_hz=100.0, integral=True, obs_dim=96, output="velocity"),
              "t1": dict(rate_hz=100.0, integral=True, obs_dim=96, output="torque")}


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


def torque_command(action, t, ref, dynamics):
    """Torque interface ("t1"): gravity-free nominal inverse dynamics along the reference plus
    TORQUE_ACTION_SCALE * action, held until the next decision. `dynamics` is a
    controllers.base.NominalDynamics (the nominal model only, as for classical controllers)."""
    q_r, qd_r, qdd_r = ref.at(t)
    return dynamics.inverse(q_r, qd_r, qdd_r) + TORQUE_ACTION_SCALE * clip_action(action)
