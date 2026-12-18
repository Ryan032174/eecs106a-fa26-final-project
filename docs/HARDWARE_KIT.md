# Hardware kit: running the benchmark controllers on the lab UR7e

**For a session, follow the one-page checklist `docs/LAB_SESSION_PLAN.md`;** this file has the background.

Goal: the same controllers as the simulation benchmark, on the real arm, through the
same node and safety layer, compared against the simulator's prediction for the
same run. Minimum useful result: one classical controller and PPO on the slow
figure-8, error logged, next to the rehearsal prediction.

**Safety rules (non-negotiable):** never alone at the robot for anything that moves it;
a partner's hand on the E-stop whenever code runs; only staff touch the gripper; motion
only with a TA present (office hours); raise the speed slider only in small steps, max
60-70 %, and write the slider value down for every run; never scale commands up to
make up for the slider; don't touch the pendant beyond reading it.

## Which runs

| | Setting | Why |
|---|---|---|
| Task | `figure8` at 0.25x (peak 0.51 rad/s), then 0.4x (0.82 rad/s) if clean; 0.4x needs `-p a_max:=6.0` (the node's default 3 rad/s^2 command-rate limit makes every controller abort; lab sweep Nov 29), only with the TA's OK | under the node's 1 rad/s cap; inside the PPO training speeds (0.25-1.0x) |
| Loop rate | `rate_hz:=100.0` for **every** controller | same interface for all (fairness); PPO decides at 50 Hz, so the loop must be a multiple of 50 |
| Controllers | PID+g, MPC (feasible ref), PID+ModelFF (feasible ref; frozen gains in results/tuned_gains_velocity_dr.json, never the results/v2/ refined gains), PPO residual, PPO (tracking reward: rehearsal 1.98 mm L2 RMSE, 0.69 deg tilt, passes the 0.15 rad joint guard (L-infinity over joints); the shaped-reward PPO did not, 5.5 deg tilt, Nov 29) | Maria's baseline, best model-based, Mihir's, both RL variants |
| Repeats | 2 per controller per speed | shows run-to-run spread |

## Step 0: on the laptop, before the lab

1. Export the policies to NumPy (the lab container has no PyTorch):

   ```
   python scripts/export_policy.py --seed 0 --ppo-dir results\ppo_tracking_pilot --out hardware\ppo_tracking_figure8_position_seed0.npz
   python scripts/export_policy.py --seed 0 --ppo-dir results\ppo_residual2_figure8
   ```
   Each prints `export check passed` (NumPy vs PyTorch actions agree to < 1e-5).
   Files land in `hardware\` (gitignored: the commit checker blocks `.npz`).

2. Rehearse every run in simulation, through the node's exact code path, and keep
   the output: these are the predictions the hardware runs are compared against.

   ```
   python scripts/hw_rehearse.py --all --speed 0.25
   python scripts/hw_rehearse.py --all --speed 0.4 --a-max 6.0
   ```

3. Copy `hardware\*.npz` to a USB stick or Google Drive (they don't go through git).

## Visit 1: lab PC, no motion (can be done alone)

```bash
distrobox enter ros2
cd ~/eecs106a-fa26-final-project && git fetch && git checkout integration && git pull
mkdir -p hardware   # copy the two .npz files here
pip install --user mujoco scipy osqp   # only if missing; ask staff if unsure
python3 scripts/hw_rehearse.py --all --speed 0.25
```
This checks, on the lab PC itself: every import works, the policy files load, and
each controller's compute time fits the 10 ms loop (a `TOO SLOW` flag means drop
that controller or lower its rate). Then build the node (see
`ros2/pid_gravity_control/README.md`) and do **dry runs** (sends nothing):

```bash
ros2 run ur7e_utils enable_comms     # terminal 1
# terminal 2 (every terminal that runs the node):
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/eecs106a-fa26-final-project
ros2 run pid_gravity_control hardware_node --ros-args -p rate_hz:=100.0 -p speed:=0.25 \
  -p gains_file:=$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json
ros2 run pid_gravity_control hardware_node --ros-args -p rate_hz:=100.0 -p speed:=0.25 \
  -p controller:=PPO -p policy_file:=$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz
```
Check the logs in `~/ur7e_hw_logs/`: loop dt median near 10 ms, p99 well under 25 ms.
Write down the speed-slider value.

## Visit 2: TA office hours, partner on the E-stop

First, inside `distrobox enter ros2` (the container may be named `ros`), run
`bash ~/eecs106a-fa26-final-project/scripts/lab_preflight.sh` (pulls integration, rebuilds the
node, checks the policy files, rehearses; moves nothing). If anything fails, dry runs only and
post the output in the group. Then, in EVERY terminal that runs the node:
`source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/eecs106a-fa26-final-project`
(without it the gains file is not found and the node refuses to start).

0. Start pose: the arm rests at the lab tuck pose, far from the figure-8 start (HOME_Q);
   the node refuses live runs unless the arm is within 0.3 rad of the start. The TA performs
   or supervises the move from tuck to the start (HOME_Q, base kept at 4.725 = HOME_Q + 2*pi)
   with the course's approved method (pendant or the course validator); the repo has no
   verified intermediate joint targets for it. If the TA will not do it, dry runs only. Never
   send a large joint move to scaled_joint_trajectory_controller directly. The node subtracts
   the base's whole turn from its readings, so every controller (PPO included) sees the
   simulator's angles and the base never unwinds. Back to tuck at the end the same way.
1. Servo step tests at 20 % slider (`scripts/hw_step_test.py`, see its docstring),
   then the same at 40 %: tells us whether the slider scales velocity commands.
2. Live runs, slowest and simplest first; stop at the first surprise:

   ```bash
   # add -p dry_run:=false to each; one at a time; partner on the E-stop
   ros2 run pid_gravity_control hardware_node --ros-args -p dry_run:=false -p rate_hz:=100.0 -p speed:=0.25 \
     -p gains_file:=$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json                       # PID+g
   ... same + -p "controller:=MPC (feasible ref)"
   ... same + -p "controller:=PID+ModelFF (feasible ref)"
   ... -p controller:=PPO -p policy_file:=$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz
   ... -p "controller:=PPO residual" -p policy_file:=$UR7E_BENCH_ROOT/hardware/residual_figure8_position_seed0.npz
   ```
   The node moves to the start, switches to velocity streaming, runs, holds 1 s,
   sends zeros and switches back, also on Ctrl-C, on a joint error over 0.15 rad,
   stale joint states (> 100 ms) or a loop that keeps running late.
3. Copy `~/ur7e_hw_logs/` off the machine (USB/Drive) and note the slider for each file.

## After

Each run prints the benchmark's `tracking_metrics` (L2 position RMSE, orientation).
Compare with the rehearsal prediction for the same controller and speed: the gap is
the sim-to-real error of our servo model. Known reasons it may be large: the slider
scaling velocity commands, servo bandwidth/delay still at placeholder values until the
step tests are fitted (`scripts/servo_id.py`), ROS transport latency, and gains tuned
at 125 Hz (PID+g), 250 Hz (MPC) and 500 Hz (PID+ModelFF) in simulation now running at 100 Hz (the node warns).
