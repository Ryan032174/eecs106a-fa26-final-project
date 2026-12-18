# Lab session: Mon Nov 23

**Goal:** leave with four sets of files, so the hardware scripts can be written from facts instead of guesses:

1. **Setup facts:** ROS topics, controllers, PolyScope version, payload, TCP and gripper.
2. **Joint noise:** 20 s of `/joint_states` with the arm still.
3. **Kinematics check:** 5 poses, each with joint angles and the tool pose.
4. **Staff answers** to the questions in section E.

**What moves:**

- Nothing in sections 0–B moves the arm.
- In section C, the arm moves only through the class's own `tuck` command and by hand in freedrive.
- No step tests today unless staff explicitly approve them.

**Sources:** the commands come from the *EECS C106A FA26 Robot Usage Guide* and Labs 3, 5 and 7, except those marked **(not in guide)**. If a command marked (not in guide) fails, write the error down and move on.

Type every command exactly as shown. A command block never contains comments, so you can copy a whole block.

---

## Rules (from the guide; non-negotiable)

- **Never alone.** A teammate or staff member must be there.
- **Hand on the E-stop whenever code is running on the robot.** Moving the UR7e without a hand on the E-stop means a 0 on the lab.
- Press the E-stop if the arm is about to hit something, moves fast or jerkily, or does anything unexpected.
- Push or pull the arm only **after enabling freedrive**, and move it slowly. Pulling too fast shuts the robot down.
- Only course staff may install or remove the gripper.
- Students in their own lab section have priority, so be ready to give up the station.

**After pressing the E-stop:**

1. Release it by turning it clockwise until it pops up.
2. In a second terminal, while `enable_comms` is still running in the first, run:
   ```bash
   ros2 run ur7e_utils reset_state
   ```

---

## 0. Before touching the robot (5 min)

Sit at **workstation 6, 7, 8, 9 or 10**; those are the UR7e stations. Log in with **your own** account.

Open a terminal and check the container works:

```bash
distrobox list
```

- **If you see a table:** note the container name in the NAME column. Lab 3 names it `ros2`; on Friday yours was `ros`. Use that name wherever this sheet says `ros2`, then continue.
- **If you see `database disk image is malformed` (Friday's error):** stop here and show the error to staff.
  - Lab 3's official way to rebuild the container is below. The broken database probably also needs a podman reset first, so **ask staff before running any of it**.
  - A reset only deletes containers, not the files in your home folder (`~/ros_workspaces` stays).
  - Do **not** use someone else's account unless they are sitting with you.

Lab 3's rebuild, only with staff OK:

```bash
podman system reset --force
inst-containers-setup
~ee106a/create-ros2-container
distrobox list
```

The last line should now show a table with `ros2`.

Enter the container and check the robot setup:

```bash
distrobox enter ros2
echo $EE106_UR_ROBOT_NAME   # expect: r2d2
echo $EE106_UR_ROBOT_IP     # expect: 192.168.1.101
echo $ROS_DISTRO           # expect: humble
mkdir -p ~/lab_1123 && cd ~/lab_1123
```

You should see three things:

- **Robot name:** write it down. Use the SAME arm every session.
- **Robot IP:** a number like `192.168.x.x`.
- **ROS version:** `humble`.

If any of the three is blank, tell staff.

**Terminal 1** (leave it running all session):

```bash
distrobox enter ros2
ros2 run ur7e_utils enable_comms
```

The gripper opens and closes; that means it worked.

For **every new terminal** after this, first run:

```bash
distrobox enter ros2
cd ~/lab_1123
```

---

## A. Setup facts (nothing moves, ~15 min)

**Terminal 2:**

```bash
ros2 topic list > topics.txt
ros2 node list > nodes.txt
ros2 pkg executables ur7e_utils > ur7e_utils.txt
ros2 control list_controllers > controllers.txt
ros2 control list_hardware_interfaces > hw_interfaces.txt
ros2 topic info -v /scaled_joint_trajectory_controller/joint_trajectory > traj_topic.txt
ros2 topic hz /joint_states
```

`ros2 topic hz` keeps printing. After about 10 seconds, **photograph the last printout** (it shows the average rate), then press **Ctrl+C**.

Check the files are not empty:

```bash
wc -l *.txt
```

Every file should have more than 0 lines. A `0` next to `controllers.txt` or `hw_interfaces.txt` is fine (those two commands are not in the guide). Write that down.

**Copy the class's UR7e model file** (read-only, nothing moves). It is in your Lab 3 `forward_kinematics` package:

```bash
find ~/ros_workspaces -name "ur7e_flattened.urdf" -not -path "*/install/*" -not -path "*/build/*" -exec cp {} ~/lab_1123/ \;
ls ~/lab_1123/*.urdf
```

If `ls` finds nothing, skip it. The joint axes were already checked against the Lab 7 twists, so this file is a backup.

**On the teach pendant** (look only, change nothing), take photos of:

- [ ] **PolyScope version:** the About screen (expected 5.22).
- [ ] **Payload:** the mass and centre of gravity, on the **Installation** tab (look for Payload, under General or TCP; the menu varies by version).
- [ ] **TCP:** the tool offset, on the same tab.
- [ ] **The gripper:** its label or model plate.

---

## B. Joint noise with the arm still (2 min)

Nobody touches the arm or the table during this step. In terminal 2:

```bash
ros2 topic echo /joint_states > joint_states_still.txt
```

Wait **at least 20 seconds** (the Nov 23 recording ran 62 s), then press **Ctrl+C**. Ctrl+C lets the file finish writing; closing the window would not.

Check the file is not empty:

```bash
wc -l joint_states_still.txt
```

It should be several thousand lines.

---

## C. Kinematics check (5 poses, ~30 min, partner required)

**1. Tuck.** Hand on the E-stop. In terminal 2:

```bash
ros2 run ur7e_utils tuck
```

Wait until the arm stops.

**2. Freedrive.** Hand on the E-stop. In terminal 2:

```bash
ros2 run ur7e_utils freedrive
```

Leave it running while you pose the arm.

**3. Choose 5 poses**, moving the arm slowly by hand:

- each pose changes **every** joint compared with the others;
- stay clear of the table;
- avoid a fully stretched or fully folded arm;
- keep the wrist joints away from their limits.

**4. Record each pose** with the arm still. Open **terminal 3** (`distrobox enter ros2` and `cd ~/lab_1123` first). For pose 1:

```bash
ros2 topic echo --once /joint_states > pose_1_joints.txt
ros2 run tf2_ros tf2_echo base_link wrist_3_link
```

`tf2_echo` keeps printing. After the first printout:

1. **Photograph the terminal.** The Translation and the Quaternion must both be readable.
2. Press **Ctrl+C**.

Repeat for poses 2 to 5, changing the number in the file name: `pose_2_joints.txt`, `pose_3_joints.txt`, and so on.

**5. Finish.**

1. Stop freedrive with **Ctrl+C** in terminal 2.
2. Hand on the E-stop, then run:

```bash
ros2 run ur7e_utils tuck
```

Check the files:

```bash
ls -l pose_*_joints.txt
```

You should see 5 files, none of size 0.

You don't need to fill in the CSV at the lab. Send Ryan the five joint files and the five tf2_echo photos, and he will build the CSV and run the check.

---

## D. If time remains, and only with staff approval: how velocity commands are sent

Lab 7's code streams joint velocities to `/forward_velocity_controller/commands` at about 100 Hz, capped at 1 rad/s. It switches controllers with `ros2 control switch_controllers`, so the procedure is known. Today, nothing moves. Ask staff:

- [ ] May we use `forward_velocity_controller` for single-joint velocity step tests during a **supervised** session, at most 0.4 rad/s, about 1 s per step?
- [ ] Is 1 rad/s the class's hard cap for velocity commands, or only Lab 7's choice?

Write their answers down. Do not send any command you wrote yourself today.

---

## E. Questions for staff

1. **Interface:** Lab 7 streams joint velocities through `forward_velocity_controller`. May our project use it for every controller we test on hardware?
2. **Speed scaling:** does the trajectory controller's speed scaling stay at 100%, or can it change during a run?
3. **Step tests:** may we book a **supervised** slot for velocity step tests on one joint, starting at 0.1–0.4 rad/s? Larger steps (about 1.2 rad/s) are needed later to identify the acceleration limit.
4. **Gripper:** which exact model is mounted, and what is its mass? Can staff remove it for our runs, or should we model it?
5. **Payload:** is the PolyScope payload setting correct for the gripper? May we change it if we attach a known test mass?
6. **Booking:** how do we book the same arm for future sessions?
7. **Account:** if not already fixed, who resets my distrobox state?

---

## Before leaving (from the guide)

**1. Pack the files into one archive**, in any terminal:

```bash
cd ~
tar czf lab_1123.tgz lab_1123
ls -l lab_1123.tgz
```

**2. Get the archive off the lab PC.** Email `~/lab_1123.tgz` to yourself from the browser, or copy it to a USB stick.

**3. Shut everything down cleanly:**

- Press **Ctrl+C** in **every** terminal, including `enable_comms`. Not Ctrl+Z: that only pauses the process.
- Press **Ctrl+D** in each terminal to exit the container.
- Type `logout`.
- Click the Power icon (top right) → **Log Out...**

---

## What to send Ryan afterwards

- `lab_1123.tgz` (or the text files inside it, including the `.urdf` if found)
- the photos: pendant screens, gripper label, the `/joint_states` rate, and the 5 tf2_echo printouts
- the staff answers to section E, and to section D if you asked

Ryan will then:

- write the ROS recorder script using the real topic names;
- replace the simulator's sensor-noise placeholder with the measured value;
- run the kinematics check against the real arm;
- plan the step tests.