# UR7e lab session: PID+g derivative test (step-by-step guide)

Robot: **r2d2**. Repo on the lab account: **`~/ur7e-bench`**. About **30 minutes** of robot time.

**Why this session.** On Dec 4 the PID+g runs (quarter integral gain) tracked well but buzzed. Splitting the
logged command into its P, I and D parts shows the **D (derivative) part makes most of the command jitter**
(about 10 times the P part). This session runs the same controller with **half the derivative gain**, right
after a repeat of the Dec 4 run, so both are filmed and logged on the same day. Only PID+g runs; the step
tests, PPO and MPC are already done.

Do every step in order. Each step says what to type, what you should see, and what to do if you don't.
Copy commands exactly. One box = one command.

---

## Safety rules (read before starting)

**People**
- [ ] Every step marked **MOTION** needs **two people**: one types, one keeps a hand on the **E-stop** and does nothing else.
- [ ] The **TA has approved this session** and is present or reachable (follow the lab's rule).
      If you are alone, or there is no TA approval: do steps 1-6 only (no motion), then stop.

**What the slider does**
- The pendant speed slider **multiplies every velocity command**: at 40 % the arm moves at 0.4 times what
  the controller asks. Set it **only with the commands in this guide** (never on the pendant), and check it
  at the start of every block.

**Gains files**
- Only the two files in this guide: `pidg_ki_quarter.json` and `pidg_ki_quarter_kd_half.json`.
- Never run `controller:=PID+g` with `tuned_gains_velocity_dr.json`, at **any** slider (it oscillated with a
  squeak at 40 % on Dec 4).

**Stopping**
- Stop a run with **Ctrl-C** in terminal 2, then wait for the prompt (the program sends zeros, saves its log
  and switches controllers back).
- Since the Dec 5 update the program also stops cleanly if its terminal is closed, and it ignores Ctrl-Z.
  Still: **never close terminal 2** during a run and **never press Ctrl-Z**.
  If Ctrl-Z is pressed by mistake (the terminal prints `Stopped`): type `fg` and press Enter right away.
  The run keeps going either way, but Ctrl-C only reaches it again after `fg`. Hand on the E-stop meanwhile.
- **Press the E-stop immediately** if you see any of:
  - a wobble or vibration (growing **or steady**),
  - a loud, repeated or growing squeak or grinding,
  - the arm moving in a direction you did not expect,
  - the word `WATCHDOG`,
  - the program ending, freezing or printing a Python error (`Traceback`) **while the arm is still moving**.
- A **faint, steady buzz** like Dec 4's PID+g runs is expected for run A (that is what this session measures):
  write "buzz" in the table and let the run finish. Anything louder than Dec 4, or growing: Ctrl-C.

**After an E-stop**
1. Ctrl-C in terminal 2 and wait for the prompt.
2. Run `ros2 control list_controllers` and check `scaled_joint_trajectory_controller` is **active**.
   If not, see the last row of the message table.
3. Copy the terminal text into a file in `~/ur7e_hw_logs/` (select all, copy, paste into a text editor, save).
4. Only the TA releases the E-stop.
5. Go to step 10 (save logs). Do not start more runs without the TA.

**Filming**
- Film **every live run** from the same spot as Dec 4 (phone fixed, whole arm in view), with sound.
  Start filming before pressing Enter; stop after the prompt returns.

---

## Step 1: Open terminal 1 and enter the robot container

```bash
distrobox enter ros2
```
**You should see:** a prompt containing `@ros2` (for example `user@ros2:~$`).
**If not:** try `distrobox enter ros`.

In this same terminal:
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```
**You should see:** no error. Run this line in **every new terminal**.

---

## Step 2: Update the code (no motion)

Check the two policy files are in place first (the preflight checks them):
```bash
ls $UR7E_BENCH_ROOT/hardware/*.npz
```
**You should see:** `ppo_tracking_figure8_position_seed0.npz` and `residual_figure8_position_seed0.npz`.
**If one is missing:** copy it from the team Drive into `~/ur7e-bench/hardware/` before going on.

```bash
git -C $UR7E_BENCH_ROOT status --short
```
**You should see:** nothing, or only lines under `results/`.
**If other files are listed:** post the output in the group chat and wait.

```bash
bash $UR7E_BENCH_ROOT/scripts/lab_preflight.sh
```
If it asks for a **username and password**: username = Ryan's GitHub username, password = the read-only
GitHub token Ryan gives you (never paste it into shared notes).
**You should see** at the end: **`All good.`** (takes a few minutes). The same line mentions
`HARDWARE_KIT.md`: ignore that and continue with this guide.
**If it prints FAILED:** post the last 20 lines in the group chat and wait.
If the failed line is about **NumPy**: run `python3 -m pip uninstall -y numpy`, then run the preflight again.

Source again (the preflight rebuilt the code):
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```
Check the new gains file is there:
```bash
ls $UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter_kd_half.json
```
**You must see** the file path printed back (no "No such file"). If not: post in the group chat and stop.

---

## Step 3: Connect to the robot (terminal 1, leave it running)

On the **teach pendant**, the robot must be powered on and the external-control program running (as in the
labs). Then in terminal 1:
```bash
ros2 run ur7e_utils enable_comms
```
**You should see** many lines, including `Configured and activated scaled_joint_trajectory_controller`.
**Leave this terminal open. Do not type in it again.**

---

## Step 4: Open terminal 2 and check the controllers (no motion)

New terminal:
```bash
distrobox enter ros2
```
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```
```bash
ros2 control list_controllers
```
**You should see:** `scaled_joint_trajectory_controller ... active` and `forward_velocity_controller ... inactive`.
**If not:** Ctrl-C in terminal 1, run `enable_comms` again, then check again.

**All remaining commands go in terminal 2.**

---

## Step 5: Slider to 20 % (no motion)

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.2}"
```
**You should see:** `success=True`.
```bash
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
**You should see:** `data:` about **20** (19.9 to 20.1).

---

## Step 6: Dry run (no motion)

```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=true
```
**You should see** after about 35 seconds: `Run complete`, then `Saved ...`, `EE RMSE ...`, `loop dt median ...`.
The arm does **not** move.
**If you see `ABORT`, `Traceback` or `No executable found`:** post the text in the group chat and stop.

**Alone or without TA approval: stop here.**

---

## Step 7: Bring the arm to the start pose (MOTION)

First check where the arm is:
```bash
ros2 topic echo /joint_states --once
```
Match each number under `position:` to the joint **name** listed under `name:` (same order).

| Joint name | Start pose | Tuck pose |
|---|---|---|
| shoulder_pan_joint | 4.712 (or -1.571) | 4.728 |
| shoulder_lift_joint | -1.571 | -1.849 |
| elbow_joint | 1.571 | -1.426 |
| wrist_1_joint | -1.571 | -1.405 |
| wrist_2_joint | -1.571 | 1.582 |
| wrist_3_joint | 0.000 | -3.139 |

- **Every joint within 0.05 of the start pose:** skip the moves, go to step 8.
- **Every joint within 0.05 of the tuck pose** (the pan number must be between 4.65 and 4.80): do the three moves below.
- **Anything else** (including a pan near -1.57 with the other joints at tuck): **do not run the moves**.
  Ask the TA to bring the arm to tuck or to the start pose.

Run the moves **one at a time**. Continue only after the terminal shows `Goal finished with status: SUCCEEDED`.
Any other status (`ABORTED`, `REJECTED`, an error): do **not** run the next move; check the pose and call the TA.
At 20 % slider each move takes up to about a minute. Moves 2 and 3 rotate some joints by about 1.6 to 3.1 rad:
that is expected. To stop a move: Ctrl-C (cancels it) or the E-stop.

Move 1:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 0.0, -1.405, 1.582, -3.139], velocities: [0,0,0,0,0,0], time_from_start: {sec: 10}}]}}"
```
Move 2:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.571, 0.0, -1.571, -1.571, 0.0], velocities: [0,0,0,0,0,0], time_from_start: {sec: 12}}]}}"
```
Move 3:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.712, -1.571, 1.571, -1.571, -1.571, 0.0], velocities: [0,0,0,0,0,0], time_from_start: {sec: 8}}]}}"
```
Check again with `ros2 topic echo /joint_states --once`: every joint within 0.05 of the start pose column.

---

## Step 8: PID+g runs at slider 40 %, speed 0.1 (MOTION)

The slider is at 20 % from step 5. Set it to 40 %:
```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.4}"
```
```bash
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
`data:` about **40**.

For **each** run below, in this order:
1. Run the **dry run** (no motion, about 35 s). It must show `Run complete`. Do not write down a dry run's EE RMSE.
2. Start filming. Run the **live** command. The arm first moves slowly to the exact start (a few seconds),
   then runs the figure-8 for about 35 s. **Watch the whole run.**
3. At the end, write the **EE RMSE** number, buzz yes/no and the clock time in the table.

Between runs you do not need the staged moves: the figure-8 ends close to its start, and each live run moves
the arm there by itself. If a live run prints `arm is ... rad from the reference start`, call the TA.

**Any wobble (steady or growing) or a loud or repeated squeak:** Ctrl-C (E-stop if it does not stop), write
"limit cycle" in the table, and **do not run that gains file again**.
**`ABORT: tracking error`:** the safety stop worked. Write it down. **No retry.**

### 8a. Run A: quarter integral (repeat of Dec 4)

Same controller and gains as Dec 4. Expect a faint buzz and an EE RMSE around 0.2-0.4 mm.
Dry run:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=true
```
Live:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=false
```

### 8b. Run B: quarter integral and half derivative

New: same as run A with half the derivative gain. Expect less buzz. In simulation both give 0.24 mm.
Dry run:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter_kd_half.json" -p dry_run:=true
```
Live:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter_kd_half.json" -p dry_run:=false
```

---

## Step 9 (optional): slider 60 %, speed 0.15

**Only if** runs A and B were both clean (no ABORT, no wobble, nothing louder than Dec 4) **and** the TA agrees.

Slider to 60 %:
```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.6}"
```
```bash
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
`data:` about **60**. Same procedure and stop rules as step 8 (runs last about 25 s).

### 9a. Run C: quarter integral at 60 %

Dry run:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=true
```
Live:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=false
```

### 9b. Run D: quarter integral and half derivative at 60 %

Dry run:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter_kd_half.json" -p dry_run:=true
```
Live:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8 -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter_kd_half.json" -p dry_run:=false
```

---

## Step 10: Save the logs (before leaving)

Arm back to tuck: the TA does it or supervises it.

In terminal 2:
```bash
cd ~ && tar czf ur7e_hw_logs_$(date +%Y%m%d_%H%M).tgz ur7e_hw_logs $(ls -d .ros/log 2>/dev/null); ls -la ~/ur7e_hw_logs_*.tgz
```
**You should see:** the file listed with its size.
Upload the newest `ur7e_hw_logs_<date>_<time>.tgz` to the team Drive, with a photo of the filled-in table
and any saved terminal text.

Then stop terminal 1 with **Ctrl-C**.

---

## Run table

| # | Run | Gains file | Slider | Speed | EE RMSE mm / ABORT / limit cycle | Buzz or squeak? | Clock time | Video? |
|---|---|---|---|---|---|---|---|---|
| A | PID+g quarter integral | pidg_ki_quarter | 40 % | 0.1 | | | | |
| B | PID+g quarter integral, half derivative | pidg_ki_quarter_kd_half | 40 % | 0.1 | | | | |
| C | (optional) as A | pidg_ki_quarter | 60 % | 0.15 | | | | |
| D | (optional) as B | pidg_ki_quarter_kd_half | 60 % | 0.15 | | | | |

---

## If you see this message

| Message | What it means | What to do |
|---|---|---|
| `Package 'pid_gravity_control' not found` or `ur7e_bench not found under ...` | This terminal is not set up | Run the `source ... && export ...` line (step 1), then retry. |
| `no /joint_states - is enable_comms running?` | Robot not connected | Check terminal 1 still runs `enable_comms` and the pendant program is running. |
| `waiting for service to become available...` | Robot not connected yet | Make sure `enable_comms` runs (step 3); Ctrl-C and retry the command. |
| `arm is ... rad from the reference start` | Not at the start pose | Live run refused. Call the TA (step 7's rules). |
| `timed out waiting for the action` / `did not reach the start pose` | The run's small start move failed | Check the pose (step 7 table). At the start pose: run the same command again. Otherwise call the TA. |
| `move-to-start trajectory rejected` / `action server not available` | Driver or pendant program down | See step 3; check the pendant. |
| `ABORT: tracking error ... > 0.15 rad` | Safety stop | Write it down. No retry. |
| `WATCHDOG` | Program stalled; zeros were sent | E-stop if anything moves. Stop the session, step 10. |
| `could not activate the streaming controller` | Controller switch failed | Run `ros2 control list_controllers` and post the output. |
| Pendant shows **Protective stop**, or its program stopped | Robot stopped itself | Ctrl-C in terminal 2, call the TA (do not unlock it yourself). Afterwards: TA restarts the program, redo step 4, the slider check and step 7's pose check. |
| `list_controllers` shows `forward_velocity_controller` **active** after a run ended | Switch-back did not happen | Run: `ros2 control switch_controllers --deactivate forward_velocity_controller --activate scaled_joint_trajectory_controller` and check again. |
