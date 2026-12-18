# UR7e lab runbook, Dec 4 (r2d2): every step, every command

> Historical record of the Dec 4 afternoon session. **Do not follow sections 8 and 9**: the original
> PID+g gains limit-cycled with a squeak at 40 % and must not be run again. Section 7 (tuck -> start
> pose) is still the reference for the staged moves. For the next session use `docs/LAB_GUIDE_NEXT.md`.

Figure-8 only. The TA asked to ramp the slider 20 % -> 40 % -> 60 %. Rule: **speed = slider / 4**
(20 % -> `speed:=0.05`, 40 % -> `speed:=0.1`, 60 % -> `speed:=0.15`); faster than that, the controllers hit
the command cap and stop. Arm motion only with the TA's OK and someone's hand on the E-stop. Write the
slider value and speed next to every run.

Repo folder on this account: `~/ur7e-bench` (if yours is elsewhere, change `UR7E_BENCH_ROOT` below).

---

## 0. Every new terminal, first

Inside the ROS container (`distrobox enter ros2`, or `ros`):
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```

## 1. One-time setup on a fresh account (skip if already done)

```bash
cd ~ && git clone -b integration https://YOUR_GITHUB_USERNAME@github.com/Ryan032174/eecs106a-fa26-final-project.git ur7e-bench
export UR7E_BENCH_ROOT=~/ur7e-bench
pip install --user mujoco scipy osqp
mkdir -p ~/ros_workspaces/project/src && cd ~/ros_workspaces/project/src && ln -sfn $UR7E_BENCH_ROOT/ros2/pid_gravity_control .
mkdir -p $UR7E_BENCH_ROOT/hardware
```
Copy `ppo_tracking_figure8_position_seed0.npz` and `residual_figure8_position_seed0.npz` into `~/ur7e-bench/hardware/`.
The password for the clone is the read-only GitHub token, never pasted into shared notes.

## 2. Preflight (no motion)

```bash
bash $UR7E_BENCH_ROOT/scripts/lab_preflight.sh
```
Must end with **All good** (5 of 5 rehearsal ok). Then run section 0's `source` line again in this terminal.

## 3. Connect to the robot: terminal 1 (leave it running)

```bash
ros2 run ur7e_utils enable_comms
```

## 4. Checks: terminal 2

```bash
ros2 control list_controllers
```
`forward_velocity_controller` **inactive**, `scaled_joint_trajectory_controller` **active**.

## 5. Slider to 20 % (start of the ramp)

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.2}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
Must print `data: 20.0`. Same two commands with `0.4` / `0.6` later; always check the printed value.

## 6. Dry runs (no motion, alone is fine)

PID+g (at 20 %, so `speed:=0.05`):
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.05 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=true
```
PPO:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz" -p dry_run:=true
```
Both end with **Run complete**, loop dt median about 10 ms, no WATCHDOG. "Far from the start" is expected while the arm is at tuck.

---

## 7. Tuck -> start pose (TA's OK, E-stop partner). One move at a time; check after each.

The slider also slows these moves: at 20 % each takes about 5x its stated time (50-60 s), at 60 % about 1.7x.

Move 1:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 0.0, -1.405, 1.582, -3.139], velocities: [0,0,0,0,0,0], time_from_start: {sec: 10}}]}}"
```
Check: elbow about 0.0, lift about -1.571, the rest unchanged.

Move 2:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 0.0, -1.571, -1.571, 0.0], velocities: [0,0,0,0,0,0], time_from_start: {sec: 12}}]}}"
```
Check: the three wrists at -1.571, -1.571, 0.0; lift and elbow unchanged.

Move 3:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.712, -1.571, 1.571, -1.571, -1.571, 0.0], velocities: [0,0,0,0,0,0], time_from_start: {sec: 8}}]}}"
```
Check:
```bash
ros2 topic echo /joint_states --once
```
`/joint_states` order is pan, wrist_2, wrist_3, wrist_1, elbow, lift: about **4.712, -1.571, 0.000, -1.571, 1.571, -1.571**.
Move 3 puts the base at 4.712 (exactly HOME_Q + 2π, was 4.728 on Dec 3): then the node has nothing left to move
before a run, which avoids its start-move timeout at a low slider (seen on Dec 3 at 20 %).

## 8. Slider ramp with PID+g (TA's request), one live run per step

PID+g only; dry run first at each step if the TA wants (same command with `dry_run:=true`).
If a run aborts: keep the log, retry at most once. Stop the session at a WATCHDOG line or any unexpected
motion. The node refuses to start more than 0.3 rad from the start pose.

**Step 1: slider 20 %, `speed:=0.05`** (twin in simulation: 0.15 mm; run about 75 s)
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.05 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
**Step 2: slider 40 %, `speed:=0.1`** (twin: 0.12 mm; about 37 s)
```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.4}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
**Step 3: slider 60 %, `speed:=0.15`** (twin: 0.10 mm; about 25 s)
```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.6}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
Do not run faster than speed = slider / 4: at 20 % with 0.08x or 40 % with 0.15x the controllers saturate and stop.

## 8b. The other controllers, at 60 % and `speed:=0.15` only

Only PID+g goes through the ramp: at 20 % PID+ModelFF stops early and PPO's error grows to about 9 mm.
Dry run first for each (`dry_run:=true`), then 1-2 live runs.

**PPO** (twin: 1.98 mm)
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz" -p dry_run:=false
```
**MPC (feasible ref)** (twin: 0.20 mm)
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
**PID+ModelFF (feasible ref)** (twin: 0.11 mm)
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="PID+ModelFF (feasible ref)" -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
**PPO residual** (twin: 0.11 mm)
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="PPO residual" -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/residual_figure8_position_seed0.npz" -p dry_run:=false
```

Each run prints its EE RMSE and loop timing at the end and saves a log to `~/ur7e_hw_logs/`.

## 9. Optional: 80 % step-up (only if sections 8 and 8b were clean AND the TA explicitly agrees)

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.8}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
Must print `data: 80.0`. Then PID+g and PPO from section 8b/8 with `-p speed:=0.25` instead of `-p speed:=0.15`,
dry run first. Twins at 80 %, 0.25x: PID+g 0.11 mm, PPO 1.78. **Never above 80 %.** Set it back to 60 % afterwards.

No 0.4x, no wrist task. Step tests only if the TA asks.

## 10. Back to tuck

The TA performs or supervises it, as in section 7.

## 11. Before leaving

```bash
cd ~ && tar czf ur7e_hw_logs_dec4.tgz ur7e_hw_logs
```
Upload `~/ur7e_hw_logs_dec4.tgz` to Drive and list the slider value and speed for each run.
Send the terminal output of any aborted run.

---

## If something goes wrong

| Message | What to do |
|---|---|
| `joint outside the allowed box` / far from start | Arm not at the start pose: redo section 7 (TA). |
| `timed out waiting for the action` | Start move too slow at a low slider (known at 20 %): if the arm is already at the start, just run again; the node skips the move. |
| `tracking error ... > 0.15 rad` | The safety stop worked. Save the log, check the slider value and that speed = slider / 4, retry once at most. |
| `WATCHDOG` | The loop stalled and the node sent zeros. Stop the session, send the log. |
| `no /joint_states` | Terminal 1 (`enable_comms`) is not running, or the pendant program is stopped. |
| `could not activate the streaming controller` | Check `ros2 control list_controllers` (section 4). |
| `not a git repository` | Use the clone into `~/ur7e-bench` (section 1). |
| `Package 'pid_gravity_control' not found` | Run section 2 (preflight builds it), then section 0 again. |
