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
pytest                       # 13 tests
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

Setup: torque mode at 500 Hz, figure-8 at 0.25–1.0× speed (references start and
end at rest), placeholder residual
friction, joint-angle noise of 1e-4 rad. Gains were tuned with Optuna
(30 trials × 3 seeds) on 0.5× and 1.0× **without domain randomization**.

* **In-distribution:** PID + feedforward reaches 0.26–0.71 mm RMSE, and CTC
  0.56–1.06 mm. CTC has no integral action, so the residual friction leaves it a
  small persistent error.
* **Unmodeled +2 kg payload:** CTC degrades gracefully to about 3.6–3.9 mm.
  The tuned PID's large integral gain makes the wrist **unstable** (39–62 mm).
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

## References

Every source below has been opened and checked against what we use it for
(two independent review rounds), and its title, authors and venue were checked
against the source itself; venues are given only where the source states them. Only add a reference here after the same check.

**Benchmarking method**
- Kunapuli, Welde, Jayaraman, Kumar, [Leveling the Playing Field: Carefully Comparing Classical and Learned Controllers for Quadrotor Trajectory Tracking](https://arxiv.org/abs/2506.17832) (RSS 2025; [project page](https://pratikkunapuli.github.io/rl-vs-gc)). Source of the fairness rules: same objective, same tuning data, same feedforward/preview. Geometric-controller gains tuned with Optuna on the RL reward; 10-waypoint preview for both controllers.
- Song et al., [Reaching the Limit in Autonomous Racing: Optimal Control versus Reinforcement Learning](https://arxiv.org/pdf/2310.10943) (Science Robotics, DOI 10.1126/scirobotics.adg1462). With the objective equalized on the nominal model, MPC and RL tied on lap time.
- Mahmood et al., [Benchmarking Reinforcement Learning Algorithms on Real-World Robots](https://ar5iv.labs.arxiv.org/html/1809.07731). On UR5, Dynamixel and Create 2 tasks, scripted controllers beat RL where a good script was easy to write.
- Henderson et al., [Deep Reinforcement Learning that Matters](https://ar5iv.labs.arxiv.org/html/1709.06560). Two groups of 5 identically configured TRPO runs differed significantly; motivates our >= 10 seeds.
- Agarwal et al., [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) (NeurIPS 2021 proceedings). Interquartile mean, stratified bootstrap CIs, probability of improvement (rliable).

**UR5e / UR7e robot**
- Universal Robots, [DH parameters for calculations of kinematics and dynamics](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/). One table for "UR5e/UR7e": identical DH parameters, link masses and centres of mass (inertias listed as zero for links 1-5).
- Universal Robots, [Max joint torques](https://www.universal-robots.com/articles/ur/robot-care-maintenance/max-joint-torques/). UR5/UR5e/UR7e: 150, 150, 150, 28, 28, 28 Nm.
- Universal Robots, [UR7e datasheet](https://www.universal-robots.com/manuals/latest/en/datasheets/ur7e/). 7.5 kg payload, 850 mm reach.
- Universal Robots, [Release note 5.23](https://www.universal-robots.com/articles/ur/release-notes/release-note-software-version-523x/). Direct torque control (500 Hz) first available in PolyScope 5.23, so not on the lab's 5.22 arms.
- Clochiatti et al., [Electro-mechanical modeling and identification of the UR5 e-series robot](https://www.cambridge.org/core/product/1AE5BAE866D9046F79C4B159BEA2B45F/core-reader) (Robotica 42(7), 2024). UR5e: 100:1 gearing, reflected motor inertia dominant, viscous + Coulomb friction.
- Google DeepMind, [MuJoCo Menagerie UR5e](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/universal_robots_ur5e/README.md). Source model (converted from the ROS-Industrial URDF; position actuators, which we replace with torque motors).

**Closest precedents and design evidence**
- Pane, Nageshrao, Kober, Babuska, [Reinforcement learning based compensation methods for robot manipulators](https://lirias.kuleuven.be/bitstream/123456789/676136/2/Pane2019ReinforcementLearningBased.pdf) (Engineering Applications of Artificial Intelligence; accepted manuscript (c) 2018). PD, MPC, ILC and RL compensators on a real UR5 at 125 Hz with velocity commands: the closest precedent to our velocity-interface comparison.
- Aljalbout et al., [On the Role of the Action Space in Robot Manipulation Learning and Sim-to-Real Transfer](https://arxiv.org/pdf/2312.03673). Over 250 PPO agents, 13 action spaces, real Franka Panda: torque actions transferred worst on reaching (64 +- 27 % real vs 100 % sim); velocity/delta actions best. Motivates our velocity-action RL.
- Zakka et al., [MuJoCo Playground](https://arxiv.org/html/2502.08844v1). GPU-parallel MJX training with sim-to-real transfer; planned GPU training stack.
- NVIDIA, [UR10e gear-insertion sim-to-real](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/). 60 Hz RL policy outputting joint-position steps into a 500 Hz URScript impedance controller; zero-shot transfer.
- Kleff et al., [High-frequency nonlinear model predictive control of a manipulator](https://mg.is.mpg.de/publications/kleff2021high) (ICRA 2021). DDP-based NMPC at 1 kHz on a torque-controlled 7-DoF arm; reference for the task-space NMPC extension.
- Howell et al., [Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo](https://arxiv.org/abs/2212.00541v2) (MuJoCo MPC). iLQG, gradient and predictive-sampling planners on the same MuJoCo model.