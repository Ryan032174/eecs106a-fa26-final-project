# UR7e lab session: tuck demo (step-by-step guide)

Robot: **r2d2**. Repo on the lab account: **`~/ur7e-bench`**. About **30-40 minutes** of robot time.

**What this session does.** It runs the figure-8 **around the tuck pose** (task `figure8_tuck`, see
[TUCK_DEMO.md](TUCK_DEMO.md)) with MPC and PID+g, and optionally residual PPO. The arm starts where it rests,
so there are **no staged moves** to HOME. Every run is filmed.

**Before the session (at home, not in the lab):** the tuck code must be on `origin/integration`, because the
preflight only accepts that branch. Check on GitHub that `integration` contains `docs/LAB_GUIDE_TUCK.md`.
If it does not, **stop: this guide cannot be used yet.**

Do every step in order. Copy commands exactly. One box = one command.

---

## Safety rules (read before starting)

All the safety rules of [LAB_GUIDE_NEXT.md](LAB_GUIDE_NEXT.md) apply unchanged. In short:

- [ ] Every step marked **MOTION** needs **two people**: one types, one keeps a hand on the **E-stop** and does nothing else.
- [ ] The **TA has approved this session** and is present or reachable.
      If you are alone, or there is no TA approval: do steps 1-7 only (no motion), then stop.
- Set the slider **only with the commands in this guide**, and check it at the start of every block.
- Stop a run with **Ctrl-C** in terminal 2, then wait for the prompt. Never close terminal 2, never press Ctrl-Z.
- **Press the E-stop immediately** for: a wobble or vibration (growing **or steady**), a loud, repeated or
  growing squeak, motion in an unexpected direction, `WATCHDOG`, or the program ending, freezing or
  printing `Traceback` **while the arm is still moving**.
- A faint, steady buzz during PID+g runs is expected (as on Dec 4). Write "buzz" in the table.

**New for tuck (read this):**
- The tool moves **+-15 cm sideways** (along the base's x axis) and up to **8 cm lower** than where it rests at tuck,
  and 8 cm higher. Step 6 checks that nothing is in that space.
- **Never** run `controller:=PID+g` with `tuned_gains_velocity_dr.json` (it oscillated on Dec 4).
- **Plain PPO is not part of this session.** In simulation it drifts at tuck and the node stops it after about 3 s.

**After an E-stop:** Ctrl-C in terminal 2, wait for the prompt, run `ros2 control list_controllers`, save the
terminal text into `~/ur7e_hw_logs/`. Only the TA releases the E-stop. Go to step 12. No more runs without the TA.

**Filming:** film every live run from a fixed spot with the whole arm in view, with sound. Start filming before
pressing Enter; stop after the prompt returns.

---

## Step 1: Terminal 1, enter the robot container

```bash
distrobox enter ros2
```
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```
Run this `source` line in **every new terminal**.

---

## Step 2: Update the code (no motion)

```bash
git -C $UR7E_BENCH_ROOT status --short
```
**You should see:** nothing, or only lines under `results/`. Otherwise post the output in the group chat and wait.

```bash
bash $UR7E_BENCH_ROOT/scripts/lab_preflight.sh
```
**You should see** at the end: **`All good.`** If it prints FAILED: post the last 20 lines and wait.
(Username/password prompt: same as in LAB_GUIDE_NEXT step 2.)

Source again (the preflight rebuilt the code):
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```
Check the tuck task is there:
```bash
python3 -c "import sys; sys.path.insert(0, '$UR7E_BENCH_ROOT'); from ur7e_bench.references import TASKS; print('figure8_tuck' in TASKS)"
```
**You must see:** `True`. If `False` or an error: the tuck code is not on this PC. **Stop.**

---

## Step 3: Simulated twin on the lab PC (no motion, no robot needed)

This runs the hardware node's exact code against the simulator, with the slider modelled. One command per controller:
```bash
cd $UR7E_BENCH_ROOT && python3 scripts/hw_rehearse.py --controller "MPC (feasible ref)" --task figure8_tuck --speed 0.1 --slider 0.4
```
```bash
cd $UR7E_BENCH_ROOT && python3 scripts/hw_rehearse.py --controller PID+g --gains-file results/hardware_variants/pidg_ki_quarter.json --task figure8_tuck --speed 0.1 --slider 0.4
```
```bash
cd $UR7E_BENCH_ROOT && python3 scripts/hw_rehearse.py --controller "PPO residual" --policy-file hardware/residual_figure8_position_seed0.npz --task figure8_tuck --speed 0.1 --slider 0.4
```
**You should see** (about a minute each):

| Line | Expected (twin) |
|---|---|
| `MPC (feasible ref) ok` | RMSE about 0.22 mm |
| `PID+g ok` | RMSE about 0.23 mm |
| `PPO residual ok` | RMSE about 0.13 mm |

**If MPC or PID+g says `ABORTED`, or is above 1 mm:** post the output and **stop the session**.
**If PPO residual says `ABORTED` or its file is missing:** skip step 11 (residual PPO) later. Everything else still runs.

---

## Step 4: Connect to the robot (terminal 1, leave it running)

Pendant: robot powered on, external-control program running. Then:
```bash
ros2 run ur7e_utils enable_comms
```
**You should see** `Configured and activated scaled_joint_trajectory_controller`. **Do not type in this terminal again.**

---

## Step 5: Terminal 2, controllers and slider 40 % (no motion)

```bash
distrobox enter ros2
```
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/ur7e-bench
```
```bash
ros2 control list_controllers
```
**You should see:** `scaled_joint_trajectory_controller ... active`, `forward_velocity_controller ... inactive`.

```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.4}"
```
```bash
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
**You should see:** `data:` about **40**.

**All remaining commands go in terminal 2.**

---

## Step 6: Check the arm is at tuck, and the space around it (no motion)

```bash
ros2 topic echo /joint_states --once
```
Match each number under `position:` to its joint **name** (same order):

| Joint name | Tuck pose | Allowed range |
|---|---|---|
| shoulder_pan_joint | 4.728 | 4.43 to 5.03 |
| shoulder_lift_joint | -1.849 | -2.15 to -1.55 |
| elbow_joint | -1.426 | -1.73 to -1.13 |
| wrist_1_joint | -1.405 | -1.71 to -1.10 |
| wrist_2_joint | 1.582 | 1.28 to 1.88 |
| wrist_3_joint | -3.139 | -3.44 to -2.84 |

- **Every joint in its range:** continue. (Each live run first makes a small slow move to the exact tuck pose.)
- **Anything else** (e.g. the arm is at the HOME start pose, or the pan reads about -1.55): **do not continue.**
  Ask the TA to bring the arm to tuck.

**Clearance (TA, with the arm at tuck):** look at the gripper tip. During the run it moves up to **15 cm to
each side** (left/right along the base's x axis), and up to **8 cm up and 8 cm down**. Nothing (table,
mount, cables, the camera person) may be within that box plus about 10 cm. If anything is: **stop**, and
move the object or skip the session.

---

## Step 7: Dry runs (no motion)

A dry run computes everything and sends nothing. Do all three; each takes about 35 s.

```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8_tuck -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=true
```
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8_tuck -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=true
```
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="PPO residual" -p task:=figure8_tuck -p speed:=0.1 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/residual_figure8_position_seed0.npz" -p dry_run:=true
```
(Skip the third one if step 3 said to skip residual PPO.)

**Each must show:** `Building reference figure8_tuck at speed 0.1`, then `Run complete`, `Saved ...`, `EE RMSE ...`.
The arm does **not** move. Ignore the dry run's EE RMSE (nothing moved).
**It must NOT show** `arm is ... rad from the reference start`. If it does, the arm is not at tuck: back to step 6.
**`joint readings shifted by whole turns` must NOT appear** either (at tuck no shift is needed). If it does: stop, post the text.

**Alone or without TA approval: stop here.**

---

## Step 8: Run 1, MPC at slider 40 %, speed 0.1 (MOTION)

MPC goes first: on Dec 4 it was the smoothest controller on the arm.

1. Check the slider is still 40 % (step 5's `speed_scaling` command).
2. Start filming. Run:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8_tuck -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
3. The arm first moves slowly to the exact tuck pose (about 3 s), then draws the figure-8 for about 34 s.
   **Watch the whole run.** The first stroke goes diagonally sideways and up.
4. Write the **EE RMSE**, buzz yes/no and the clock time in the table. Expected: about **0.2 mm**.

The run ends about 14 cm sideways from tuck (normal: the figure-8 does not close). The next live run moves the
arm back to tuck by itself before it starts.

**`ABORT: tracking error`:** the safety stop worked. Write it down. **No retry; stop the session (step 12).**
**Any wobble or loud squeak:** Ctrl-C (E-stop if it does not stop), write "limit cycle", stop the session.

---

## Step 9: Run 2, PID+g at slider 40 %, speed 0.1 (MOTION)

Only if run 1 was clean. Same procedure as step 8. Expected: about **0.2-0.35 mm** with a faint buzz.
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8_tuck -p speed:=0.1 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=false
```
If the buzz is louder than Dec 4 or growing: Ctrl-C, write it down, and skip PID+g in step 10.

---

## Step 10 (optional): slider 60 %, speed 0.15 (MOTION)

**Only if** runs 1 and 2 were both clean **and** the TA agrees. Speed must stay at or below slider / 4.
```bash
ros2 service call /io_and_status_controller/set_speed_slider ur_msgs/srv/SetSpeedSliderFraction "{speed_slider_fraction: 0.6}"
```
```bash
ros2 topic echo /speed_scaling_state_broadcaster/speed_scaling --once
```
`data:` about **60**. Same procedure (runs last about 23 s). Expected: about 0.2 mm each.

Run 3, MPC:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8_tuck -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=false
```
Run 4, PID+g:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8_tuck -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=false
```

---

## Step 11 (optional): Run 5, residual PPO at slider 40 %, speed 0.1 (MOTION)

**Only if** step 3's residual PPO line was `ok`, its dry run in step 7 was clean, runs 1-2 were clean, and the TA agrees.
Set the slider back to 40 % (step 5's two commands, `data:` about 40). Then:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="PPO residual" -p task:=figure8_tuck -p speed:=0.1 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/residual_figure8_position_seed0.npz" -p dry_run:=false
```
Expected: about **0.13 mm**. Same stop rules.

---

## Step 12: Arm back to tuck, save the logs (before leaving)

The last run left the arm about 14 cm from tuck. Check with `ros2 topic echo /joint_states --once`. To return
it, the TA uses the pendant, or (TA present, slider 40 %, hand on the E-stop) this small, slow move of about
0.2 rad over 10 s:
```bash
ros2 action send_goal /scaled_joint_trajectory_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{trajectory: {joint_names: [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint], points: [{positions: [4.728, -1.849, -1.426, -1.405, 1.582, -3.139], velocities: [0,0,0,0,0,0], time_from_start: {sec: 10}}]}}"
```
Run it only if every joint is within 0.3 of the tuck column in step 6. It must end with `Goal finished with status: SUCCEEDED`.

Save the logs:
```bash
cd ~ && tar czf ur7e_hw_logs_$(date +%Y%m%d_%H%M).tgz ur7e_hw_logs $(ls -d .ros/log 2>/dev/null); ls -la ~/ur7e_hw_logs_*.tgz
```
Upload the newest `.tgz` to the team Drive with a photo of the table and the videos. The new logs are named
`<controller>_figure8_tuck_x<speed>_<dry|live>_<date>.npz`. Then stop terminal 1 with **Ctrl-C**.

---

## Run table

| # | Controller | Gains / policy | Slider | Speed | Twin [mm] | EE RMSE mm / ABORT / limit cycle | Buzz? | Clock time | Video? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MPC (feasible ref) | tuned_gains_velocity_dr | 40 % | 0.1 | 0.22 | | | | |
| 2 | PID+g | pidg_ki_quarter | 40 % | 0.1 | 0.23 | | | | |
| 3 | (opt.) MPC (feasible ref) | tuned_gains_velocity_dr | 60 % | 0.15 | 0.19 | | | | |
| 4 | (opt.) PID+g | pidg_ki_quarter | 60 % | 0.15 | 0.21 | | | | |
| 5 | (opt.) PPO residual | residual_figure8_position_seed0.npz | 40 % | 0.1 | 0.13* | | | | |

\* Twin with the published residual snapshot. The lab's own residual file may differ: use step 3's number.

---

## If you see this message

The message table of [LAB_GUIDE_NEXT.md](LAB_GUIDE_NEXT.md#if-you-see-this-message) applies. Additional for tuck:

| Message | What it means | What to do |
|---|---|---|
| `KeyError: 'figure8_tuck'` | The tuck code is not on this PC | Stop. Step 2's check should have caught this. |
| `arm is ... rad from the reference start` | Not at tuck | Live run refused. Step 6 table; call the TA. |
| `joint readings shifted by whole turns` | The arm is not at the tuck pose the code expects | Stop and post the text. Do not run live. |
