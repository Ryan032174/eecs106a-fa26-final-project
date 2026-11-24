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
                  (reported only; NOT in the shared tuning cost yet)
Transient = first `t_transient` seconds; steady = the rest.
"""
from __future__ import annotations

import numpy as np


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
        out[f"ee_rmse_mm{suffix}"] = 1e3 * float(np.sqrt(np.mean(e_ee**2)))
        out[f"ee_peak_mm{suffix}"] = 1e3 * float(e_ee.max())
        out[f"joint_peak_rad{suffix}"] = float(e_q.max())
    if getattr(r, "tcp_R", None) is not None and getattr(r, "tcp_R_ref", None) is not None:
        E = r.tcp_R @ r.tcp_R_ref.T
        cos = np.clip((np.trace(E, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
        ang = np.degrees(np.arccos(cos))
        out["ori_rms_deg"] = float(np.sqrt(np.mean(ang**2)))
        out["ori_peak_deg"] = float(ang.max())
    tau = r.tau
    out["effort_rms_nm"] = float(np.sqrt(np.mean(np.sum(tau**2, axis=1))))
    dtau = np.diff(tau, axis=0)
    out["smooth_rms_nm"] = float(np.sqrt(np.mean(np.sum(dtau**2, axis=1))))
    out["saturation_frac"] = float(np.mean(r.saturated))
    out["compute_ms_median"] = 1e3 * float(np.median(r.compute_s))
    out["compute_ms_p99"] = 1e3 * float(np.percentile(r.compute_s, 99))
    return out


# Cost charged for every step an episode did not complete (protective stop or divergence):
# the same per-remaining-step penalty the RL env uses (rl_env.MAX_STEP_COST), so an early
# stop can never look cheaper than finishing the task.
UNSAFE_STEP_COST = 50.0


def episode_cost(r, w_tau: float = 1e-9, w_dtau: float = 1e-6, ori_lever_m: float = 0.0) -> float:
    """Undiscounted mean of the shared per-step cost
    c_k = ||p_k - p_ref,k||_2^2 + (L theta_k)^2 + w_tau ||tau_k||_2^2 + w_dtau ||tau_k - tau_(k-1)||_2^2
    (positions in metres, torques in Nm, theta_k = orientation error angle in rad).
    L = ori_lever_m converts orientation error to an equivalent tool-tip distance:
    0 (default, "position" cost) ignores orientation; 0.1 m ("pose" cost) makes
    1 deg count like 1.75 mm. Weights keep tracking dominant: most of
    ||tau||_2 is required feedforward, so a large w_tau would penalize the
    feedforward itself. The same c_k is the RL reward's negative.
    NOTE: which cost is THE shared one is still a team decision (design issue 3)."""
    e2 = np.sum((r.tcp - r.tcp_ref) ** 2, axis=1)
    t2 = np.sum(r.tau**2, axis=1)
    dt2 = np.concatenate([[0.0], np.sum(np.diff(r.tau, axis=0) ** 2, axis=1)])
    c = e2 + w_tau * t2 + w_dtau * dt2
    if ori_lever_m > 0.0:
        E = r.tcp_R @ r.tcp_R_ref.T
        th = np.arccos(np.clip((np.trace(E, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
        c = c + (ori_lever_m * th) ** 2
    c = c[np.isfinite(c)]
    n_total = max(getattr(r, "n_expected", 0) or len(r.t), len(c))
    if len(c) < n_total:                     # stopped early: charge the missing steps
        c = np.concatenate([c, np.full(n_total - len(c), UNSAFE_STEP_COST)])
    return float(np.mean(c))
