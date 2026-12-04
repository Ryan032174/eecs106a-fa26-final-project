# Lab session plan (live hardware runs)

One page, in order. Updated Dec 4 after the first live runs on r2d2 (Dec 3). Details and
background: `docs/HARDWARE_KIT.md`.

**Rules:** nothing that moves the arm without a TA's OK AND a second person with a hand on the
E-stop. Alone, do parts A-C only. Write the speed-slider value down for every run.

**What changed since Dec 3.** The pendant speed slider scales the velocity commands exactly by its
value (measured on r2d2: arm speed / commanded speed = 0.20, 0.40, 0.60 at slider 20, 40, 60 %). At
0.25x every tuned controller then hits the 1 rad/s command cap and aborts on the 0.15 rad tracking
check (Dec 3: 1.97 s, 5.12 s, 9.78 s). The slider may not go to 100 %, so all runs use
**slider 60 % and `speed:=0.15`**. In simulation with the slider modelled (it reproduces the Dec 3
aborts to within 0.05 s) every shortlist controller completes there with commands peaking near
0.62 rad/s, well under the cap.

Every command below uses `$UR7E_BENCH_ROOT` (on r2d2: `export UR7E_BENCH_ROOT=~/eecs106a-integration`).

## A. Before leaving (laptop)

- [ ] `hardware\ppo_tracking_figure8_position_seed0.npz` and `hardware\residual_figure8_position_seed0.npz`
      are on the lab PC in `$UR7E_BENCH_ROOT/hardware/` (they were there on Dec 3). If not, copy them
      from the laptop (USB/Drive). Do not use `ppo_figure8_position_seed0.npz` (old shaped-reward PPO).

## B. Lab PC setup (no motion, alone is fine)

In every terminal:
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/eecs106a-integration
```
```bash
git -C $UR7E_BENCH_ROOT status --short      # only results/log files; post anything else before going on
bash $UR7E_BENCH_ROOT/scripts/lab_preflight.sh
ros2 control list_controllers
```
- [ ] Preflight ends with **"All good"** (pulls the latest integration, rebuilds the node, rehearsal 5 of 5 ok).
- [ ] `forward_velocity_controller` inactive, `scaled_joint_trajectory_controller` active.

## C. Slider to 60 % and dry runs (no motion, alone is fine)

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.6}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once      # must print data: 60.0
ros2 run ur7e_utils enable_comms                                           # terminal 1, if not running
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 \
  -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=true
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p task:=figure8 -p speed:=0.15 \
  -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz" -p dry_run:=true
```
- [ ] Both end with "Run complete"; loop dt median about 10 ms, no WATCHDOG. The far-from-start warning is
      expected while the arm is at tuck.

## D. With the TA's OK (partner on the E-stop)

1. [ ] **Tuck -> start pose**, three staged moves (worked on Dec 3), one at a time, checking after each.
       At 60 % slider each move takes about 1.7x its stated time.
   ```bash
   ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 0.0, -1.405, 1.582, -3.139], velocities: [0,0,0,0,0,0], time_from_start: {sec: 10}}]}}"
   # check: elbow about 0.0, lift about -1.571, the rest unchanged
   ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 0.0, -1.571, -1.571, 0.0], velocities: [0,0,0,0,0,0], time_from_start: {sec: 12}}]}}"
   # check: the three wrists at -1.571, -1.571, 0.0; lift and elbow unchanged
   ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 1.571, -1.571, -1.571, 0.0], velocities: [0,0,0,0,0,0], time_from_start: {sec: 8}}]}}"
   ros2 topic echo /joint_states --once
   # /joint_states order is pan, wrist_2, wrist_3, wrist_1, elbow, lift: about 4.728, -1.571, 0.000, -1.571, 1.571, -1.571
   ```
2. [ ] **Live runs, slider 60 %, `speed:=0.15`, in this order.** Dry run first (`dry_run:=true`), then 1-2
       live runs (`dry_run:=false`). The node refuses to start more than 0.3 rad from the start pose.
   ```bash
   ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
   ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz" -p dry_run:=false
   ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
   ros2 run pid_gravity_control hardware_node --ros-args -p controller:="PID+ModelFF (feasible ref)" -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
   ros2 run pid_gravity_control hardware_node --ros-args -p controller:="PPO residual" -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/residual_figure8_position_seed0.npz" -p dry_run:=false
   ```
   Simulated twins at slider 60 %, 0.15x (L2 position RMSE): PID+g 0.10 mm, PPO 1.98, MPC (feasible ref)
   0.20, PID+ModelFF (feasible ref) 0.11, PPO residual 0.11. Real numbers will be larger (servo, latency):
   that gap is the result, not a failure.
3. [ ] **If a run aborts:** keep the log, retry at most once, move on. Stop the session at a WATCHDOG
       line or any unexpected motion.
4. [ ] No 0.4x and no wrist task at 60 % slider (the commands would sit at the cap). Step tests only if the TA asks.
5. [ ] Back to tuck: the TA performs or supervises it, as for step 1.

## E. Before leaving the lab

- [ ] Copy `~/ur7e_hw_logs/` to Drive; write the slider value (60 %) next to each file name.
- [ ] Send the logs plus the terminal output of any aborted run.
