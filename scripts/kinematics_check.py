"""Check that the simulation model's kinematics match the real UR7e.

In the lab, for each of N >= 4 well-spread poses, record the 6 joint angles and
the output of

    ros2 run tf2_ros tf2_echo base_link wrist_3_link

into a CSV with one row per pose and columns

    q1,q2,q3,q4,q5,q6,x,y,z,qx,qy,qz,qw

(joint angles in rad; translation in m; quaternion as printed by tf2_echo,
order x y z w). See results/kinematics_poses_TEMPLATE.csv.

Frame conventions differ between ROS (base_link, wrist_3_link) and the MuJoCo
model (base, wrist_3_link), so this script compares only quantities that do not
depend on those conventions:

1. Positions: fits the best rigid transform (rotation + translation) between
   robot and model flange positions over all poses, plus an unknown constant
   flange-point offset, and reports the residual. A frame-convention difference
   is absorbed by the fit; a real kinematic mismatch is not.
2. Orientations: compares the relative rotation angle between every pair of
   poses, which is the same whatever base or flange axes either side uses.

Usage:  python scripts/kinematics_check.py results/kinematics_poses.csv
Pass:   position residual RMS (L2 norm per pose) < 2 mm and relative-angle
        errors < 0.5 deg (thresholds are judgment calls; report the numbers).
"""
from __future__ import annotations

import pathlib
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ur7e_bench.model import NOMINAL, build_model  # noqa: E402

POS_TOL_MM = 2.0
ANG_TOL_DEG = 0.5


def model_flange_poses(Q: np.ndarray):
    m = build_model(NOMINAL)
    d = mujoco.MjData(m)
    b = m.body("wrist_3_link").id
    P, R = [], []
    for q in Q:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        P.append(d.xpos[b].copy())
        R.append(d.xmat[b].reshape(3, 3).copy())
    return np.array(P), np.array(R)


def kabsch(A: np.ndarray, B: np.ndarray):
    """Rotation R, translation t minimizing sum ||R a_i + t - b_i||_2^2."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ S @ U.T
    return R, cb - R @ ca


def compare(Q, P_meas, R_meas):
    P_mod, R_mod = model_flange_poses(Q)

    def residual(offset):
        # Model flange point shifted by a constant offset in the model flange frame.
        A = P_mod + np.einsum("nij,j->ni", R_mod, offset)
        Rb, tb = kabsch(A, P_meas)
        return ((A @ Rb.T + tb) - P_meas).ravel()

    sol = least_squares(residual, np.zeros(3))
    res = sol.x
    err = np.linalg.norm(residual(res).reshape(-1, 3), axis=1)      # L2 per pose [m]

    ang_err = []
    n = len(Q)
    for i in range(n):
        for j in range(i + 1, n):
            a_mod = Rotation.from_matrix(R_mod[i].T @ R_mod[j]).magnitude()
            a_meas = Rotation.from_matrix(R_meas[i].T @ R_meas[j]).magnitude()
            ang_err.append(np.degrees(abs(a_mod - a_meas)))
    return {
        "pos_rms_mm": 1e3 * float(np.sqrt(np.mean(err**2))),
        "pos_max_mm": 1e3 * float(err.max()),
        "flange_offset_mm": (1e3 * res).round(2).tolist(),
        "rel_angle_err_max_deg": float(max(ang_err)),
        "per_pose_mm": (1e3 * err).round(3).tolist(),
    }


def load_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 13:
        raise ValueError("expected 13 columns: q1..q6,x,y,z,qx,qy,qz,qw")
    if len(data) < 4:
        raise ValueError("need at least 4 poses")
    Q, P = data[:, :6], data[:, 6:9]
    R = Rotation.from_quat(data[:, 9:13]).as_matrix()            # scipy order x,y,z,w
    return Q, P, R


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0 if len(sys.argv) == 2 else 2
    Q, P, R = load_csv(sys.argv[1])
    out = compare(Q, P, R)
    for k, v in out.items():
        print(f"{k:24s} {v}")
    ok = out["pos_rms_mm"] < POS_TOL_MM and out["rel_angle_err_max_deg"] < ANG_TOL_DEG
    print("RESULT:", "PASS - model kinematics match the robot" if ok else
          "FAIL - investigate before trusting the model (check joint order/units first)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())