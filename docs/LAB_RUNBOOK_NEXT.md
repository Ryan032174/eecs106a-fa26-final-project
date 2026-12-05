# UR7e lab runbook: next session (servo step tests + PPO, MPC, PID+g with less integral)

> Done on Dec 4 evening (results in the Dec 4 logs). Kept for reference; the next session is
> `docs/LAB_GUIDE_NEXT.md`.

About 45 minutes of robot time on r2d2. Figure-8 only. Arm motion only with the TA's OK and someone's
hand on the E-stop. Write the slider value and speed next to every run.

Why: on Dec 4 the tuned PID+g tracked cleanly at slider 20 % but limit-cycled at 1.1 Hz at 40 %, with
a squeak from joints reversing direction 10-30 times a second. This session (1) measures the real
servo directly with open-loop velocity steps, (2) runs the two controllers the booking cut off,
(3) tests the diagnosis with PID+g at a quarter of its integral gain.

Repo folder on the lab account: `~/ur7e-bench` (change `UR7E_BENCH_ROOT` if yours is elsewhere).

---

## 0. Every new terminal

```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```

## 1. Preflight (no motion)

```bash
git -C $UR7E_BENCH_ROOT status --short
bash $UR7E_BENCH_ROOT/scripts/lab_preflight.sh
```
Must end with **All good**; it pulls the new commit (step test + gains variant) and rebuilds. Then run section 0 again.
Check the new files are there:
```bash
ls $UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json
ros2 pkg executables pid_gravity_control      # must list step_test and hardware_node
```

## 2. Robot connection (terminal 1, leave running) and checks (terminal 2)

```bash
ros2 run ur7e_utils enable_comms
```
```bash
ros2 control list_controllers
```
`forward_velocity_controller` inactive, `scaled_joint_trajectory_controller` active.

## 3. Start pose (TA's OK, E-stop partner)

The three staged moves from `LAB_RUNBOOK_DEC4.md` section 7 (move 3 with the base at 4.712), then check:
```bash
ros2 topic echo /joint_states --once
```
About 4.712, -1.571, 0.000, -1.571, 1.571, -1.571 (order pan, wrist_2, wrist_3, wrist_1, elbow, lift).

## 4. Servo step tests (about 10 min; no controller in the loop)

Each test moves ONE joint at 0.1 rad/s (times the slider) for 1 s, pauses, then back for 1 s: it ends
where it started and never moves more than 0.1 rad. Dry run first (`dry_run:=true`), once.

For each slider value **20 %, 40 %, 60 %**: set the slider, check it, then run the base (joint 0) and the elbow (joint 2).
```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.2}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
ros2 run pid_gravity_control step_test --ros-args -p step_joint:=0 -p step_amp:=0.1 -p slider:=0.2 -p dry_run:=false
ros2 run pid_gravity_control step_test --ros-args -p step_joint:=2 -p step_amp:=0.1 -p slider:=0.2 -p dry_run:=false
```
Repeat with `0.4` and `0.6` in both the service call and `-p slider:=`. Each prints the measured/commanded
speed ratio at the end (should be close to the slider). Listen for the squeak and note which test makes it.

## 5. Controller runs at slider 40 %, `speed:=0.1` (dry run first for each)

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.4}"
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
**PPO** (simulated twin about 3 mm; expected smooth):
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz" -p dry_run:=false
```
**MPC (feasible ref)** (twin about 0.2-0.3 mm):
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
**PID+g with a quarter of the integral gain** (diagnostic; twin 0.24 mm):
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=false
```
Watch the first 2-3 seconds of every run: if a visible wobble starts and grows, E-stop. The node also stops
itself at 0.15 rad tracking error.

## 6. Optional, only if section 5 was clean and the TA agrees: slider 60 %, `speed:=0.15`

The same three commands with `speed:=0.15` (slider set to 0.6 and checked first). Not the original PID+g
gains at 60 %: they limit-cycled at 40 %.

## 7. Before leaving

Back to tuck with the TA, then:
```bash
cd ~ && tar czf ur7e_hw_logs_next.tgz ur7e_hw_logs
```
Upload to Drive with the list of runs (slider, speed, what you heard or saw).

## If something goes wrong

| Message | What to do |
|---|---|
| `step_amp must be in (0, 0.1]` | Use `-p step_amp:=0.1` or smaller. |
| `joint moved more than 0.12 rad` | The step test stopped itself: note it and send the log. |
| `Package 'pid_gravity_control' not found` / no `step_test` | Run the preflight (section 1), then section 0. |
| `tracking error ... > 0.15 rad` | Safety stop worked; save the log, retry at most once. |
| `WATCHDOG` | Loop stalled, zeros sent: stop the session and send the log. |
| `timed out waiting for the action` | Start move slow at a low slider: if the arm is at the start, run again. |
