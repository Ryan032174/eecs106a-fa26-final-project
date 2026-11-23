"""Original policy observations and residual-velocity actions, without simulator dependencies."""
import numpy as np

CONTROL_HZ = 50.0
ACTION_SCALE = 0.5  # rad/s
PREVIEW_H = 10


def build_obs(q, qd, t, ref, prev_action) -> np.ndarray:
    """Preserve the original 90 float32 features and their exact ordering."""
    q_r, qd_r, _ = ref.at(t)
    q_prev, _ = ref.preview(t, PREVIEW_H, 1.0 / CONTROL_HZ)
    return np.concatenate([
        q_r - q, qd_r - qd, q, qd, (q_prev - q).ravel(), prev_action,
    ]).astype(np.float32)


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
