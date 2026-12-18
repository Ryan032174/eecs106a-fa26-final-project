# PID + gravity compensation baseline: equations and code map

Owner: the "PID + gravity" row from the Phase 2 table.

Code:
* `ur7e_bench/controllers/pid_gravity.py`: the controllers, `VelocityPIDGravity` and `TorquePIDGravity`.
* `ros2/pid_gravity_control/`: the ROS 2 node that runs them, or any other `ur7e_bench` controller, on the lab UR7e.

It uses the shared plant, references, cost, tuner and metrics. Nothing here
has its own model or its own trajectories.

---

## 1. The plant

$$
M(q)\ddot q + C(q,\dot q)\dot q + g(q) + \tau_f(\dot q) = \tau
$$

| Term | Where it lives in the repo |
|---|---|
| $M, C\dot q$ (with armature) | `controllers/base.NominalDynamics` (`mj_inverse`, gravity off) |
| $g(q)$ | `env.UREnv._gravity_comp` (`qfrc_bias` at zero velocity of the nominal model) |
| $\tau_f$ (viscous + Coulomb) | plant only (`model.PlantParams`); controllers never see it |
| unmodeled payload | plant only (`extra_payload_kg`, randomized in `randomization.py`) |

Gravity is the gradient of the potential energy:

$$
g(q) = \frac{\partial V}{\partial q},\qquad
V(q) = -\sum_i m_i\, g_0^\top p_{c_i}(q),\qquad g_0 = (0,0,-9.81).
$$

It depends only on link masses and centres of mass, and UR publishes both for
the UR5e/UR7e. Check $\hat g(q)$ against the arm's measured joint torques at a
few still poses in the lab before relying on it.

Properties used below (from lecture): $M = M^\top \succ 0$, and $\dot M - 2C$ is skew-symmetric.

---

## 2. Torque form (`TorquePIDGravity`, reference only)

$$
\tau_{robot} = \underbrace{\hat g(q)}_{\text{UR / UREnv}} +
\underbrace{\hat M(q_r)\ddot q_r + \hat C(q_r,\dot q_r)\dot q_r}_{\tau_{ff}}
+ K_p e + K_i\xi + K_d(\dot q_r - \dot q),\qquad e = q_r - q
$$

The controller outputs everything except $\hat g(q)$. The robot adds $\hat g(q)$:
UR's `direct_torque` does this on the arm, and `UREnv` adds the nominal $g$ in
`torque` mode. Gravity is therefore counted exactly once (see the double-counting
trap in the notes).

Gains are scaled per joint like `PIDFeedforward`, using the nominal inertia
$m_{jj} = M_{jj}(q_0)$:

$$
K_p = m_{jj}\,\omega_n^2,\qquad K_d = 2\zeta\, m_{jj}\,\omega_n,\qquad K_i = K_p\,\omega_n\,k_{i,\text{frac}}.
$$

The tuned parameters are $\omega_n$, $\zeta$, $k_{i,\text{frac}}$ and $i_{\text{limit,frac}}$.

**Why each term is there:**

* **PD + gravity (Takegaki–Arimoto).** Take a setpoint and $\tau = g + K_pe - K_d\dot q$,
  with Lyapunov function $W = \tfrac12\dot q^\top M\dot q + \tfrac12 e^\top K_p e$. Then
  $\dot W = -\dot q^\top K_d\dot q \le 0$ (using the skew-symmetry), so $e \to 0$.
  Without $g$ the arm settles where $K_pe = g(q)$.
* **Integral.** It absorbs what the model gets wrong. For an unmodeled payload,
  $K_i\xi \to \Delta g$ at rest.
* **Feedforward.** If the model is exact, the error dynamics become linear and
  decoupled, $M\ddot e + K_d\dot e + K_pe + K_i\xi \approx 0$. Feedback then only
  has to fix the model error.

---

## 3. Velocity form (`VelocityPIDGravity`): what runs on the lab arm

The lab arms run PolyScope 5.22, which has no torque interface. Commands are
joint velocities on `/forward_velocity_controller/commands`, as in Lab 7. UR's
joint servo turns each command into torque, and **that servo already contains
the gravity and inverse-dynamics compensation**. `UREnv` (velocity mode) models
it the same way:

$$
\tau = \hat M(q)\,a + \hat C(q,\dot q)\dot q + \hat g(q),\qquad
a = \mathrm{clip}\big(\omega_v(\dot q_{cmd}(t-T_d) - \dot q),\ \pm a_{max}\big).
$$

$\omega_v$, $T_d$ and $a_{max}$ are placeholders in `env.py` until they are identified on the arm (`servo_id.py`).

The outer law is Lab 7 eq. (13)–(14):

$$
\boxed{\dot q_{cmd} = \dot q_r + K_pe + K_i\xi + K_d(\dot q_r - \dot q)},\qquad
\xi_k = \alpha\,\xi_{k-1} + e_k\,\delta t .
$$

Here $\dot q_r$ is the feedforward (Lab 7's $u_{ff}$). On this interface the
"gravity" in PID + gravity is UR's, supplied inside the servo. As the notes say,
the row is effectively "PID + feedforward". Substituting the law into the servo
gives

$$
\tau = \hat g(q) + \hat C\dot q + \hat M\omega_v\big[(1+K_d)(\dot q_r - \dot q) + K_pe + K_i\xi\big],
$$

which is the torque-form PID + gravity with gains scaled by $\hat M\omega_v$.

**Difference from `VelocityPIDFeedforward`: bounded windup.**

* $|K_i\xi_j| \le i_{limit}$ per joint. This is tuned, in $[0.003, 3]$ rad/s (log scale).
* Integration is frozen on a joint whose command is saturated in the direction of its error.
* The optional Lab 7 leak $\alpha$.
* $K_d$ is Lab 7's derivative term, on the measured velocity.

With $i_{limit} = \infty$, $\alpha = 1$ and $K_d = 0$, the law is identical to
`VelocityPIDFeedforward` (`test_pid_gravity_equals_velpid_ff_when_unclamped`).

**Why the clamp.** Before the sensor noise was measured (README pitfalls table), tuned VelPID+FF
went unstable on 2 of 3 tuning seeds with the unmodeled +2 kg payload, and those seeds have a
large $k_i/k_p$. An unbounded integrator can wind up while the servo cannot
follow, then overshoot and ring. Bounding $|K_i\xi|$ limits how far it can wind
up. With the measured 1.5e-5 rad sensor noise both controllers complete every +2 kg run (README, "How the baseline can be sabotaged"); see also
`test_pid_gravity_clamp_keeps_ood_payload_stable` and the evaluation in
section 4, then the lab runs.

**Decision rate.** Gains tuned at 500 Hz are not valid at a different loop rate,
so `VelocityPIDGravity` defaults to `rate_hz = 125` (the hardware node now runs every controller at 100 Hz) on the
lab PC, and is tuned at that rate.

**Results** (sim, figure-8, 1.0x, raw reference; held-out plants, +2 kg in brackets; full tables in `results/figures/summary_velocity.md`). Lab runs: none yet.

| controller | where | task / speed | payload | EE RMSE [mm] | EE peak [mm] | ori RMS [deg] |
|---|---|---|---|---|---|---|
| VelPID+FF | sim | figure8 / 1.0x | held-out (+2 kg) | 0.72 (0.93) | 1.23 (2.21) | 0.04 (0.10) |
| PID+g | sim | figure8 / 1.0x | held-out (+2 kg) | 0.39 (0.45) | 0.67 (1.31) | 0.03 (0.05) |
| PID+g | lab UR7e | | | | | |

---

## 4. Tuning and evaluation (shared pipeline)

`PID+g` is registered in `scripts/tune.py` (`SPACES["velocity"]` and `SPACES["torque"]`)
and in `ur7e_bench/controllers/factory.py` (`CLASSES`/`NAMES`), which every script uses. It uses the same budget (tuned to convergence, 40-200 trials × 3 seeds × 6 DR plants),
the same cost and the same held-out sets as every other controller:

```bash
python scripts/tune.py --mode velocity --dr 6 --only PID+g
python scripts/tune.py --mode velocity --dr 6 --task wrist --cost pose --only PID+g
python scripts/evaluate_velocity.py
python scripts/evaluate_velocity.py --task wrist --cost pose
```

`--only` merges into the existing gains files, so the other controllers' results are kept.

Velocity search space (`_pidg_params` in `scripts/tune.py`): kp $\in[0.5,300]$ log, ki $\in[0.01,10^4]$ log,
kd $\in[0,3]$ and $i_{limit}\in[0.003,3]$ log. (kd was first $[0,0.5]$; tuning seed 2 hit
the 0.5 bound, so the range was widened, as the README asks.)

The singularity stress test (11/20 meeting) is the existing `wrist` task: a 10 cm sweep
with wrist_2 near 0 (see `references.wrist_sweep`).

---

## 5. On the arm (`ros2/pid_gravity_control`)

At every tick of the node's `rate_hz` (default 100 Hz, 10 ms; a controller tuned at 125 Hz is warned about):

1. Read `/joint_states` and reorder it by name. Abort if it is older than 100 ms.
2. Build `Obs(t, q, qd)` and call `controller.act(obs, ref)`, with `ref` from `references.TASKS[task](speed)`.
   A controller with a lower `rate_hz` is held between decisions, as in `UREnv.run`.
3. Apply the shared safety layer, which is the same for every controller:
   * Lab 7's 1 rad/s cap (the whole command is scaled so its L-infinity norm, max |qd_cmd|, is at most 1 rad/s),
   * a 3 rad/s² command rate limit,
   * abort if $\max_j|e_j| > 0.15$ rad (L-infinity over joints) or a joint leaves its box.
4. Publish, log, and when finished compute `metrics.tracking_metrics` on the measured run.
   TCP poses come from nominal forward kinematics of the measured $q$.
