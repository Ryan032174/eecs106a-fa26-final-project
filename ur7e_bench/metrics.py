"""Metrics. Norms are stated explicitly.

N = number of 500 Hz stream samples in the evaluated window.

* ee_rmse_mm    = sqrt( (1/N) sum_k ||p_k - p_ref,k||_2^2 )            [mm]
* ee_peak_mm    = max_k ||p_k - p_ref,k||_2  (L-inf over time of the
                  L2 spatial error)                                     [mm]
* joint_peak_rad = max_k ||q_k - q_ref,k||_inf                          [rad]
* effort_rms_nm = sqrt( (1/N) sum_k ||tau_k||_2^2 )  (controller torque,
                  excluding the robot's gravity compensation)           [Nm]
* smooth_rms_nm = sqrt( (1/N) sum_k ||tau_k - tau_(k-1)||_2^2 )         [Nm]
* ori_rms_deg / ori_peak_deg = RMS / max over time of the TCP orientation
                  error angle |angle(R_k R_ref^T)|                       [deg]
Transient = first `t_transient` seconds; steady = the rest.
"""
from __future__ import annotations

import numpy as np

from .constraints import DEFAULT_CONSTRAINT_PENALTY, constraint_penalty, failure_constraint_penalty

W_TAU = 1e-9
W_DTAU = 1e-6
COST_PROTOCOL = "stream-cost-v1"
# An accepted episode has every sample below this cost. This is a shared failure
# guard, NOT cost/reward clipping; use it for classical controllers and RL alike.
MAX_STREAM_COST = 0.05
FAILURE_COST = MAX_STREAM_COST
PPO_REWARD_SCALE = 1e4


def stream_cost(tcp, tcp_ref, tau, previous_tau=None, *, tcp_R=None,
                tcp_R_ref=None, w_tau=W_TAU, w_dtau=W_DTAU, ori_lever_m=0.0):
    """Exact cost of one 500 Hz sample, or a batch with samples on axis 0.

    tau is logged command/servo torque BEFORE total-torque clipping, with nominal
    gravity removed. previous_tau=None makes the FIRST difference zero; otherwise
    carry it across policy decisions. No reward or cost clipping.
    """
    tau = np.asarray(tau)
    delta = np.zeros_like(tau) if previous_tau is None else tau - previous_tau
    cost = (np.sum((np.asarray(tcp) - tcp_ref) ** 2, axis=-1)
            + w_tau * np.sum(tau ** 2, axis=-1)
            + w_dtau * np.sum(delta ** 2, axis=-1))
    if ori_lever_m > 0:
        if tcp_R is None or tcp_R_ref is None:
            raise ValueError("pose cost requires measured and reference orientations")
        E = np.asarray(tcp_R) @ np.asarray(tcp_R_ref).T
        theta = np.arccos(np.clip((np.trace(E, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
        cost = cost + (ori_lever_m * theta) ** 2
    return cost


def completion_cost(cost_sum: float, expected_steps: int, observed_steps: int,
                    failed: bool = False) -> float:
    """Finite training objective, equal to the benchmark mean on completion.

    Failure charges MAX_STREAM_COST for every missing sample plus a whole
    FAILURE_COST episode penalty. Every accepted sample costs < MAX_STREAM_COST,
    so EVERY failed episode is worse than EVERY completed accepted episode.
    A failed sample with nonfinite cost or cost >= MAX_STREAM_COST is replaced
    by MAX_STREAM_COST for this surrogate only. Successful samples are exact;
    episode_cost reports infinity for failures.
    """
    if expected_steps <= 0 or not 0 <= observed_steps <= expected_steps:
        raise ValueError("invalid episode sample counts")
    cost = cost_sum / expected_steps
    if failed:
        cost += MAX_STREAM_COST * (expected_steps - observed_steps) / expected_steps + FAILURE_COST
    return float(cost)


def _window(r, lo, hi):
    m = (r.t >= lo) & (r.t < hi)
    return m


def tracking_metrics(r, t_transient: float = 1.0) -> dict:
    out = {}
    for label, (lo, hi) in {
        "all": (0.0, np.inf),
        "transient": (0.0, t_transient),
        "steady": (t_transient, np.inf),
    }.items():
        m = _window(r, lo, hi)
        e_ee = np.linalg.norm(r.tcp[m] - r.tcp_ref[m], axis=1)  # L2 per sample
        e_q = np.abs(r.q[m] - r.q_ref[m]).max(axis=1)            # L-inf per sample
        suffix = "" if label == "all" else f"_{label}"
        out[f"ee_rmse_mm{suffix}"] = 1e3 * _rms(e_ee)
        out[f"ee_peak_mm{suffix}"] = 1e3 * float(e_ee.max()) if e_ee.size else np.nan
        out[f"joint_peak_rad{suffix}"] = float(e_q.max()) if e_q.size else np.nan
    if getattr(r, "tcp_R", None) is not None and getattr(r, "tcp_R_ref", None) is not None:
        E = r.tcp_R @ r.tcp_R_ref.T
        cos = np.clip((np.trace(E, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
        ang = np.degrees(np.arccos(cos))
        out["ori_rms_deg"] = _rms(ang)
        out["ori_peak_deg"] = float(ang.max()) if ang.size else np.nan
    tau = r.tau
    out["effort_rms_nm"] = _rms(np.linalg.norm(tau, axis=1))
    dtau = np.diff(tau, axis=0)
    out["smooth_rms_nm"] = _rms(np.linalg.norm(dtau, axis=1))
    out["saturation_frac"] = float(np.mean(r.saturated)) if len(r.saturated) else np.nan
    out["compute_ms_median"] = 1e3 * float(np.median(r.compute_s)) if len(r.compute_s) else np.nan
    out["compute_ms_p99"] = 1e3 * float(np.percentile(r.compute_s, 99)) if len(r.compute_s) else np.nan
    out["failed"] = bool(getattr(r, "failed", False))
    out["failure_reason"] = getattr(r, "failure_reason", "")
    expected = getattr(r, "expected_stream_steps", 0) or len(r.t)
    out["completion_frac"] = len(r.t) / expected if expected else 0.0
    speed = getattr(r, "constraint_speed", None)
    acceleration = getattr(r, "constraint_acceleration", None)
    if speed is not None and acceleration is not None:
        out["speed_constraint_count"] = int(np.count_nonzero(speed))
        out["acceleration_constraint_count"] = int(np.count_nonzero(acceleration))
        out["constraint_decision_frac"] = (float(np.mean(np.any(speed | acceleration, axis=1)))
                                           if len(speed) else 0.0)
    return out


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2))) if len(x) else np.nan


def rollout_costs(r, w_tau=W_TAU, w_dtau=W_DTAU, ori_lever_m=0.0):
    previous = np.concatenate([r.tau[:1], r.tau[:-1]], axis=0)
    return stream_cost(r.tcp, r.tcp_ref, r.tau, previous, tcp_R=getattr(r, "tcp_R", None),
                       tcp_R_ref=getattr(r, "tcp_R_ref", None), w_tau=w_tau, w_dtau=w_dtau,
                       ori_lever_m=ori_lever_m)


def episode_cost(r, w_tau: float = W_TAU, w_dtau: float = W_DTAU, ori_lever_m: float = 0.0) -> float:
    """Undiscounted mean of the shared per-step cost
    c_k = ||p_k - p_ref,k||_2^2 + (L theta_k)^2 + w_tau ||tau_k||_2^2 + w_dtau ||tau_k - tau_(k-1)||_2^2
    (positions in metres, torques in Nm, theta_k = orientation error angle in rad).
    L = ori_lever_m converts orientation error to an equivalent tool-tip distance:
    0 (default, "position" cost) ignores orientation; 0.1 m ("pose" cost) makes
    1 deg count like 1.75 mm. Weights keep tracking dominant: most of
    ||tau||_2 is required feedforward, so a large w_tau would penalize the
    feedforward itself. RL integrates this cost over the same stream samples.
    NOTE: which cost is THE shared one is still a team decision (design issue 3)."""
    expected = getattr(r, "expected_stream_steps", 0) or len(r.t)
    if getattr(r, "failed", False) or len(r.t) == 0 or len(r.t) != expected:
        return np.inf
    c = rollout_costs(r, w_tau, w_dtau, ori_lever_m)
    if not np.all(np.isfinite(c)):
        return np.inf
    return float(np.mean(c))


def training_episode_cost(r, ori_lever_m=0.0):
    """Failure-aware finite objective used for PPO and validation tie breaks."""
    costs = rollout_costs(r, ori_lever_m=ori_lever_m)
    expected = getattr(r, "expected_stream_steps", 0) or len(r.t)
    if getattr(r, "failed", False):
        costs = np.where(np.isfinite(costs) & (costs < MAX_STREAM_COST), costs, MAX_STREAM_COST)
    total = float(costs.sum())
    return completion_cost(total, expected, len(r.t), getattr(r, "failed", False))


def rollout_constraint_penalty(r, weight=DEFAULT_CONSTRAINT_PENALTY, stream_hz=500):
    """Duration-weighted penalty, including the shorter final command interval."""
    speed = getattr(r, "constraint_speed", None)
    if speed is None:
        return 0.0
    counts = np.sum(speed, axis=1) + np.sum(r.constraint_acceleration, axis=1)
    total = 0.0
    for count, steps in zip(counts, r.decision_stream_steps):
        total += constraint_penalty(int(count), int(steps) / stream_hz, weight)
    return total


def ppo_episode_cost(r, weight=DEFAULT_CONSTRAINT_PENALTY, *, reward_scale=PPO_REWARD_SCALE,
                     ori_lever_m=0.0, stream_hz=500):
    """Positive negative-return objective: base cost plus MPC-constraint penalties.

    Keep episode_cost as the original benchmark metric. This augmented objective
    has raw reward units and is also used for PPO checkpoint selection.
    """
    cost = reward_scale * training_episode_cost(r, ori_lever_m)
    cost += rollout_constraint_penalty(r, weight, stream_hz)
    if getattr(r, "failed", False):
        expected = getattr(r, "expected_stream_steps", 0) or len(r.t)
        cost += failure_constraint_penalty(expected, len(r.t), stream_hz, weight)
    return float(cost)
