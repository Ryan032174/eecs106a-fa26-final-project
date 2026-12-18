"""Original policy observations plus direct-PPO inputs/actions, without simulator dependencies."""
import numpy as np

CONTROL_HZ = 50.0
ACTION_SCALE = 0.5  # rad/s
PREVIEW_H = 10


def build_obs(q, qd, t, ref, prev_action, control_config=None) -> np.ndarray:
    """Build the saved interface's 90 features; old checkpoints keep their ordering."""
    q_r, qd_r, _ = ref.at(t)
    q_prev, _ = ref.preview(t, PREVIEW_H, 1.0 / CONTROL_HZ)
    if (control_config or {}).get("mode") == "pure_ppo":
        # Fixed physical scales avoid a moving input distribution as errors fall.
        # Future motion is relative to the current target, separate from error.
        return np.concatenate([
            (q_r - q) / 0.05, qd_r, np.asarray(q) / np.pi, qd,
            ((q_prev - q_r) / 0.05).ravel(), prev_action,
        ]).astype(np.float32)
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


HYBRID_CONTROL_DEFAULTS = dict(
    mode="pi_residual_v2", kp=20.0, ki=40.0, lead_s=0.034,
    residual_scale=0.02, residual_cutoff_hz=5.0, integral_limit=0.1,
)
PURE_PPO_CONTROL_DEFAULTS = dict(mode="pure_ppo", velocity_scale=float(np.pi))


class TrackingCommand:
    """Shared direct PPO, legacy feedforward, and explicit hybrid action mappings.

    The hybrid is an explicitly different controller from standalone PPO. Its
    PI state uses measured tracking error only, and its velocity lead uses the
    same reference preview available to the policy. Limits are checked by the
    common harness before the servo clips; this mapper never hides violations
    by clipping the complete command.
    """

    def __init__(self, control_config=None):
        supplied = dict(control_config or {})
        mode = supplied.get("mode", "legacy")
        if mode not in ("legacy", "pi_residual_v2", "pure_ppo"):
            raise ValueError(f"unknown tracking command mode: {mode}")
        defaults = ({"mode": "legacy"} if mode == "legacy" else
                    PURE_PPO_CONTROL_DEFAULTS if mode == "pure_ppo" else HYBRID_CONTROL_DEFAULTS)
        if set(supplied) - set(defaults):
            raise ValueError("unknown tracking command configuration keys")
        self.config = {**defaults, **supplied}
        for name, value in self.config.items():
            if name != "mode" and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if mode == "pi_residual_v2":
            for name in ("residual_cutoff_hz", "integral_limit"):
                if self.config[name] <= 0:
                    raise ValueError(f"{name} must be positive")
        if mode == "pure_ppo" and not 0 < self.config["velocity_scale"] <= np.pi:
            raise ValueError("velocity_scale must be in (0, pi]")
        self.reset()

    def reset(self):
        self.integral = np.zeros(6)
        self.filtered_residual = np.zeros(6)

    @property
    def residual(self):
        """Currently applied learned velocity correction, in rad/s."""
        return self.filtered_residual

    def command(self, action, q, qd, t, ref):
        a = clip_action(action)
        if self.config["mode"] == "pure_ppo":
            # PPO supplies the entire velocity command. No reference feedforward,
            # feedback gains, inverse dynamics, filtering, or controller blending.
            self.filtered_residual = self.config["velocity_scale"] * a
            return self.filtered_residual.copy()
        if self.config["mode"] == "legacy":
            self.filtered_residual = ACTION_SCALE * a
            return velocity_command(a, t, ref)
        # Invalid actions reach the existing failure guard and never corrupt
        # state for subsequent diagnostics or episode reset.
        if not np.all(np.isfinite(a)):
            return a.copy()
        config = self.config
        error = np.asarray(ref.at(t)[0]) - np.asarray(q)
        alpha = 1.0 - np.exp(-2 * np.pi * config["residual_cutoff_hz"] / CONTROL_HZ)
        self.filtered_residual += alpha * (config["residual_scale"] * a - self.filtered_residual)
        command = (np.asarray(ref.at(t + config["lead_s"])[1]) + config["kp"] * error
                   + config["ki"] * self.integral + self.filtered_residual)
        # Match the classical PI's anti-windup: integrate only with command
        # headroom, and additionally bound the stored integral in rad*s.
        free = np.abs(command) < 0.95 * np.pi
        self.integral = np.clip(self.integral + free * error / CONTROL_HZ,
                                -config["integral_limit"], config["integral_limit"])
        return command
