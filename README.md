# UR7e benchmark: learned vs model-based control

Shared simulation, references, controllers and metrics for the MECENG 206A project:
a fair comparison of a learned controller against properly tuned model-based
controllers for trajectory tracking on a UR7e, following Kunapuli et al.,
"Leveling the Playing Field" (arXiv 2506.17832).

Every controller runs through the same environment, plant, references, command
channel and metrics. That is what makes the comparison fair.

## Layout

```
models/ur5e/          UR5e meshes + Menagerie source XML (BSD-3, see LICENSE)
ur7e_bench/
  model.py            builds the nominal and plant models (torque motors, gripper, friction)
  references.py       figure-8 task path -> IK -> q, qd, qdd references (+ shared preview)
  env.py              shared env: 1 kHz physics, 500 Hz torque stream, two command modes
  controllers/base.py controller interface + gravity-free nominal inverse dynamics
  controllers/classical.py   computed torque (CTC) and PID + inverse-dynamics feedforward
  metrics.py          tracking metrics (norms stated) and the shared per-step cost
scripts/tune.py       Optuna tuning on the shared cost, several tuning seeds
scripts/evaluate.py   speed sweep + unmodeled-payload test -> results/
tests/                sanity tests (run: pytest)
```

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
pytest                       # 6 sanity tests
python scripts/tune.py       # ~2 min on a laptop CPU -> results/tuned_gains.json
python scripts/evaluate.py   # ~30 s -> results/metrics.csv + plots
```

For GPU RL training later (MJX/Brax/JAX), use Linux. On Windows that means WSL2:
in an admin PowerShell run `wsl --install`, restart, then install CUDA-enabled JAX
inside Ubuntu (`pip install -U "jax[cuda12]"`). JAX does not support NVIDIA GPUs
on native Windows.

## How the simulated robot matches the real one

* **UR5e = UR7e.** UR publishes one dynamics table for "UR5e/UR7e" and one joint
  torque column for UR5/UR5e/UR7e: 150, 150, 150, 28, 28, 28 Nm. These limits are
  enforced in the env.
* **Torque motors replace Menagerie's position servos.**
* **Gravity is added by the "robot", not the controller.** UR's `direct_torque`
  adds gravity compensation from UR's own model, so controllers output
  gravity-free torque. The env adds gravity from the *nominal* model. An
  unmodeled payload therefore shows up as a real tracking disturbance.
* **Nominal vs plant.** Model-based controllers only see the nominal model. The
  plant adds residual friction, and optionally an unmodeled payload or
  randomized parameters.

### Command modes (`UREnv(mode=...)`)

| mode | controller outputs | notes |
|---|---|---|
| `torque` | joint torque, gravity-free | like UR `direct_torque` at 500 Hz |
| `position` | joint position targets | fixed 500 Hz PD (+ gravity) turns them into torque. The PD gains are part of the interface, so report them |

Use **one mode for every controller in a comparison**, and label every result
with its mode and decision rate.

## Adding a controller (NMPC, MPPI, RL policy)

Subclass `controllers.base.Controller`:

```python
class MyController(Controller):
    name = "MPPI"
    rate_hz = 50.0          # decision rate; env holds the command between decisions
    output = "torque"       # must match env mode

    def reset(self, ref): ...
    def act(self, obs, ref):           # obs.t, obs.q, obs.qd
        q_r, qd_r, qdd_r = ref.at(obs.t)
        q_prev, qd_prev = ref.preview(obs.t, horizon=10, step=1/self.rate_hz)  # same preview for all
        return tau  # (6,)
```

Information rules: use only `obs`, the shared `Reference` (with the agreed preview
horizon), and the nominal model. Never read the plant parameters.

## Metrics (norms explicit)

* `ee_rmse_mm`: sqrt(mean_k ‖p_k − p_ref,k‖₂²)
* `ee_peak_mm`: max_k ‖p_k − p_ref,k‖₂, the L∞-over-time norm of the L2 spatial error
* `joint_peak_rad`: max_k ‖q_k − q_ref,k‖_∞
* effort, smoothness, saturation fraction, and compute time (median and p99)
* every metric is also reported for the transient (first 1 s) and steady-state windows

The shared tuning/RL cost is `metrics.episode_cost`: per step,
‖p − p_ref‖₂² + w_τ‖τ‖₂² + w_Δτ‖Δτ‖₂², averaged without discounting.
The orientation and limit-penalty terms are still to be agreed by the team.

## First results (preliminary)

`results/rmse_vs_speed.png`, `results/error_timeseries.png`, `results/metrics.csv`

Setup: torque mode at 500 Hz, figure-8 at 0.25–1.0× speed, placeholder residual
friction, joint-angle noise of 1e-4 rad. Gains were tuned with Optuna
(30 trials × 3 seeds) on 0.5× and 1.0× **without domain randomization**.

* **In-distribution:** PID + feedforward reaches 0.27–0.76 mm RMSE, and CTC
  0.57–1.08 mm. CTC has no integral action, so the residual friction leaves it a
  small persistent error.
* **Unmodeled +2 kg payload:** CTC degrades gracefully to about 3.6–3.9 mm.
  The tuned PID's large integral gain makes the wrist **unstable** (33–61 mm).
  The gains were overfit to the training plant. This is exactly why the protocol
  tunes on the same randomized plants RL trains on. That is the next step.
* **Feedforward ablation:** with tuned PID gains, removing feedforward costs
  little at low speed but adds error spikes at 1.0×, about 3 mm peaks versus
  about 1.7 mm. With untuned gains the gap was about 4–5× in RMSE.

## Placeholders to replace with measurements

| item | where | current value |
|---|---|---|
| gripper mass and CoM (Robotiq, exact model unknown) | `model.py` | 1.0 kg, 7 cm |
| TCP offset | `model.py` | 15 cm |
| residual friction after UR's compensation | `model.PlantParams` | 0.5/0.1 Nm·s/rad viscous, 1.0/0.2 Nm Coulomb |
| armature (rotor inertia) | `model.py` | 0.1 kg·m² (Menagerie value) |
| sensor noise | `scripts/tune.py`, `scripts/evaluate.py` | 1e-4 rad |
| inner PD gains (position mode) | `env.py` | Kp 2000/500, Kd 100/25 |

## Next steps

1. Tune with domain randomization (payload, friction, armature), with the
   out-of-distribution payload test kept outside the training range.
2. Add MPPI or iLQG (MuJoCo MPC) through the same interface.
3. PPO environment wrapper around `UREnv` (MJX/Brax for GPU training).
4. Add the orientation term to the cost, and agree on the controller interface
   with the TA.
